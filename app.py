import os

# Must run before numpy is imported. OpenBLAS otherwise starts one thread per host core,
# but Render's free instance gets ~0.1 CPU: extra threads burn the CPU quota and get the
# container throttled. A load test showed ~130 ms extra on every request doing matrix
# math; one thread is plenty for our 10k x 128 products.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

from flask import Flask, request, jsonify, redirect
import firebase_admin
from firebase_admin import credentials, firestore, auth as fb_auth
from flask_cors import CORS
from dotenv import load_dotenv
import base64
import json

from recommender import Recommender, SORTS
from tmdb import TMDB

load_dotenv()

DEFAULT_TOP_N = 20
MAX_TOP_N = 50
MAX_PAGE_SIZE = 60
DEFAULT_ORIGINS = (
    "https://movie-recommendation-system-alpha-nine.vercel.app,"
    "http://localhost:5173"
)


def load_firebase_credentials():
    """Load the service account from FIREBASE_KEY_B64 (preferred) or FIREBASE_KEY_PATH.

    The decoded key is parsed in memory, so it never touches the disk.
    """
    key_b64 = os.getenv("FIREBASE_KEY_B64")
    if key_b64:
        return credentials.Certificate(json.loads(base64.b64decode(key_b64)))
    key_path = os.getenv("FIREBASE_KEY_PATH")
    if key_path and os.path.exists(key_path):
        return credentials.Certificate(key_path)
    raise RuntimeError("Set FIREBASE_KEY_B64 (or FIREBASE_KEY_PATH for local dev).")


firebase_admin.initialize_app(load_firebase_credentials())
db = firestore.client()

recommender = Recommender()
tmdb = TMDB(db=db)

app = Flask(__name__)
allowed_origins = [
    o.strip() for o in os.getenv("ALLOWED_ORIGINS", DEFAULT_ORIGINS).split(",") if o.strip()
]
CORS(app, origins=allowed_origins)

# Browser caching. The catalogue only changes when a new model is deployed, so browsers may
# reuse it for 5 minutes (stale-while-revalidate lets them show the old copy while they
# refresh it). Recommendations are personal and change with every rating: never cached.
CATALOG_CACHE = "public, max-age=300, stale-while-revalidate=3600"
CATALOG_PREFIXES = ("/movies", "/genres")


@app.after_request
def cache_headers(response):
    if request.method == "GET" and response.status_code == 200 and "Cache-Control" not in response.headers:
        if request.path.startswith(CATALOG_PREFIXES):
            response.headers["Cache-Control"] = CATALOG_CACHE
        elif request.path.startswith("/recommendations"):
            response.headers["Cache-Control"] = "private, no-store"
    return response


def get_verified_uid():
    """Return (uid, None) for a valid Firebase ID token, else (None, error response)."""
    header = request.headers.get("Authorization", "")
    if not header.startswith("Bearer "):
        return None, (jsonify({"error": "Missing bearer token"}), 401)
    try:
        decoded = fb_auth.verify_id_token(header[len("Bearer "):].strip())
    except fb_auth.CertificateFetchError:
        return None, (jsonify({"error": "Could not verify token right now"}), 503)
    except (ValueError, fb_auth.InvalidIdTokenError, fb_auth.UserDisabledError):
        return None, (jsonify({"error": "Invalid or expired token"}), 401)
    return decoded["uid"], None


def int_arg(name, default, lo, hi):
    try:
        value = int(request.args.get(name, default))
    except (TypeError, ValueError):
        value = default
    return max(lo, min(value, hi))


def _as_int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def user_signals(uid):
    """Ratings, bookmarks and page views saved by the frontend in users/{uid}.

    mlRatings   {movieId: stars 0.5-5}
    mlBookmarks [movieId]
    mlViews     {movieId: epoch ms of last visit to the movie's page}
    Malformed entries are dropped.
    """
    snap = db.collection("users").document(uid).get()
    doc = (snap.to_dict() or {}) if snap.exists else {}
    ratings = {}
    for movie_id, rating in (doc.get("mlRatings") or {}).items():
        try:
            rating = float(rating)
        except (TypeError, ValueError):
            continue
        if _as_int(movie_id) is not None and 0.5 <= rating <= 5.0:
            ratings[int(movie_id)] = rating
    bookmarks = [b for b in map(_as_int, doc.get("mlBookmarks") or []) if b is not None]
    views = {}
    for movie_id, ts in (doc.get("mlViews") or {}).items():
        if _as_int(movie_id) is not None and isinstance(ts, (int, float)):
            views[int(movie_id)] = ts
    return ratings, bookmarks, views


@app.route("/")
def home():
    return jsonify({
        "status": "ok",
        "dataset": recommender.meta["dataset"],
        "movies": len(recommender.items),
        "model": "implicit ALS + biased MF (fold-in)",
        "posters": tmdb.enabled,
    })


@app.route("/genres")
def genres():
    return jsonify(recommender.all_genres)


@app.route("/movies")
def movies():
    ids = request.args.get("ids")
    if ids:
        try:
            wanted = [int(x) for x in ids.split(",") if x.strip()][:MAX_PAGE_SIZE]
        except ValueError:
            return jsonify({"error": "ids must be comma-separated integers"}), 400
        return jsonify({"results": recommender.get_many(wanted)})
    sort = request.args.get("sort", "popular")
    if sort not in SORTS:
        return jsonify({"error": f"sort must be one of {sorted(SORTS)}"}), 400
    genre = request.args.get("genre") or None
    if genre and genre not in recommender.genre_index:
        return jsonify({"error": "unknown genre"}), 400
    return jsonify(recommender.search(
        q=request.args.get("q", "")[:100],
        genre=genre,
        sort=sort,
        page=int_arg("page", 1, 1, 10_000),
        page_size=int_arg("pageSize", 24, 1, MAX_PAGE_SIZE),
    ))


@app.route("/movies/<int:movie_id>")
def movie_detail(movie_id):
    movie = recommender.get(movie_id)
    if movie is None:
        return jsonify({"error": "Movie not found"}), 404
    movie["overview"] = tmdb.details(movie_id, **tmdb_args(movie)).get("overview")
    movie["similar"] = recommender.similar(movie_id, n=int_arg("similar", 12, 1, 30))
    return jsonify(movie)


def tmdb_args(movie):
    return {"tmdb_id": movie["tmdbId"], "title": movie["title"], "year": movie["year"]}


@app.route("/poster/<int:movie_id>")
def poster(movie_id):
    """Keyed by MovieLens movieId so the TMDB lookup can fall back to title + year."""
    movie = recommender.get(movie_id)
    if movie is None:
        return jsonify({"error": "Movie not found"}), 404
    url = tmdb.poster_url(movie_id, request.args.get("size", "w342"), **tmdb_args(movie))
    if not url:
        return jsonify({"error": "No poster"}), 404
    res = redirect(url, code=302)
    res.headers["Cache-Control"] = "public, max-age=604800"  # browsers reuse it for a week
    return res


@app.route("/recommendations")
def recommendations():
    uid, err = get_verified_uid()
    if err:
        return err
    ratings, bookmarks, views = user_signals(uid)
    strategy, recs, shares = recommender.recommend(
        ratings, n=int_arg("top", DEFAULT_TOP_N, 1, MAX_TOP_N), bookmarks=bookmarks, views=views)
    return jsonify({
        "uid": uid,
        "strategy": strategy,
        "basedOnRatings": len(ratings),
        "signals": {"ratings": len(ratings), "bookmarks": len(bookmarks), "views": len(views)},
        "signalShares": shares,
        "recommendations": recs,
    })


if __name__ == "__main__":
    app.run(debug=os.getenv("FLASK_DEBUG") == "1")
