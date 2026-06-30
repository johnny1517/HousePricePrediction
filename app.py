import os
import traceback

from datetime import datetime

from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    session,
    flash,
    abort,
)
from werkzeug.security import generate_password_hash, check_password_hash

from db import init_db, connect_db, now_iso
from ml_utils import try_load_model, format_indian_rupees


app = Flask(__name__)

# Secret key for session signing

app.secret_key = os.environ.get("FLASK_SECRET_KEY", "dev-secret-key-change-me")

# Paths
MODEL_PATHS = [
    os.path.join(os.path.dirname(__file__), "model.pkl"),
    os.path.join(os.path.dirname(__file__), "model.joblib"),
]

DB_FILE = os.environ.get("FLASK_DB_FILE", "database.db")


# Initialize database
init_db(DB_FILE)

# Load ML model lazily once at startup
MODEL = None
MODEL_ERROR = None

for p in MODEL_PATHS:
    m, err = try_load_model(p)
    if m is not None:
        MODEL = m
        MODEL_ERROR = None
        break
    MODEL_ERROR = err

# If model.pkl is trained as a dict bundle, unwrap it so MODEL.predict works.
# (train_model.py stores {"model": <pipeline>, "feature_order": [...] }.)
if isinstance(MODEL, dict) and 'model' in MODEL:
    MODEL = MODEL['model']


def login_required(fn):

    from functools import wraps

    @wraps(fn)
    def wrapper(*args, **kwargs):
        if not session.get("user_id"):
            flash("Please login to continue.", "warning")
            return redirect(url_for("home"))
        return fn(*args, **kwargs)

    return wrapper


@app.route('/')
def home():
    return render_template('login.html')


@app.route('/login', methods=['POST'])
def login():
    username = (request.form.get('username') or '').strip()
    password = request.form.get('password') or ''

    if not username or not password:
        flash("Username and password are required.", "danger")
        return redirect(url_for('home'))

    conn = connect_db(DB_FILE)
    with conn:
        row = conn.execute("SELECT id, username, password_hash FROM users WHERE username = ?", (username,)).fetchone()

    if row is None or not check_password_hash(row['password_hash'], password):
        flash("Invalid username or password.", "danger")
        return redirect(url_for('home'))

    session.clear()
    session['user_id'] = row['id']
    session['username'] = row['username']

    return redirect(url_for('dashboard'))


@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = (request.form.get('username') or '').strip()
        password = request.form.get('password') or ''
        confirm_password = request.form.get('confirm_password') or ''

        if not username or not password or not confirm_password:
            flash("All fields are required.", "danger")
            return redirect(url_for('register'))

        if len(username) < 3:
            flash("Username must be at least 3 characters.", "danger")
            return redirect(url_for('register'))

        if password != confirm_password:
            flash("Passwords do not match.", "danger")
            return redirect(url_for('register'))

        if len(password) < 6:
            flash("Password must be at least 6 characters.", "danger")
            return redirect(url_for('register'))

        password_hash = generate_password_hash(password)

        conn = connect_db(DB_FILE)
        try:
            with conn:
                conn.execute(
                    "INSERT INTO users (username, password_hash, created_at) VALUES (?, ?, ?)",
                    (username, password_hash, now_iso()),
                )
        except Exception:
            flash("Username already exists.", "danger")
            return redirect(url_for('register'))

        flash("Registration successful. Please login.", "success")
        return redirect(url_for('home'))

    return render_template('register.html')


@app.route('/logout')
def logout():
    session.clear()
    flash("Logged out successfully.", "success")
    return redirect(url_for('home'))


@app.route('/dashboard')
@login_required
def dashboard():
    user_id = session['user_id']

    conn = connect_db(DB_FILE)
    # Stats from predictions
    rows = conn.execute(
        "SELECT predicted_price FROM predictions WHERE user_id = ? ORDER BY id DESC",
        (user_id,),
    ).fetchall()

    predicted_prices = [r['predicted_price'] for r in rows if r['predicted_price'] is not None]

    total_predictions = len(predicted_prices)

    def safe_stats(vals):
        if not vals:
            return None
        return {
            'avg': sum(vals) / len(vals),
            'min': min(vals),
            'max': max(vals),
        }

    s = safe_stats(predicted_prices)
    avg_price = format_indian_rupees(s['avg']) if s else '—'
    min_price = format_indian_rupees(s['min']) if s else '—'
    max_price = format_indian_rupees(s['max']) if s else '—'

    # Chart data - simple bucketing of recent predictions
    recent = predicted_prices[:50][::-1]  # older->newer
    if not recent:
        recent = [0]

    # Distribution: bucket into 6 ranges
    if predicted_prices:
        mn, mx = min(predicted_prices), max(predicted_prices)
        if mn == mx:
            buckets = [mx]
            labels = ['Same price']
            values = [len(predicted_prices)]
        else:
            bucket_count = 6
            step = (mx - mn) / bucket_count
            buckets = [mn + i * step for i in range(bucket_count)]
            labels = [f"{int(b)//1000}k" for b in buckets]
            values = [0] * bucket_count
            for v in predicted_prices:
                idx = min(bucket_count - 1, int((v - mn) / step))
                values[idx] += 1
    else:
        labels = ['—']
        values = [0]

    # Recent series for line chart
    recent_labels = [datetime.utcnow().strftime('%H:%M')] * len(recent)
    # Make simple increasing labels by index (since we may not have timestamps)
    recent_labels = [f"#{i+1}" for i in range(len(recent))]

    stats = {
        'total_houses': 1250,  # marketing stat
        'avg_price': avg_price,
        'max_price': max_price,
        'min_price': min_price,
        'total_predictions': total_predictions,
    }

    return render_template(
        'dashboard.html',
        user={'id': user_id, 'username': session.get('username')},
        stats=stats,
        price_distribution={'labels': labels, 'values': values},
        recent_series={'labels': recent_labels, 'values': [round(v, 2) for v in recent]},
    )



def validate_prediction_inputs(form):

    errors = {}

    data = {}

    def get_float(name):
        v = form.get(name)
        if v is None:
            return None
        try:
            return float(v)
        except Exception:
            return None

    def get_int(name):
        v = form.get(name)
        if v is None:
            return None
        try:
            return int(v)
        except Exception:
            return None

    # area
    area = get_float('area')
    if area is None or area < 100 or area > 10000:
        errors['area'] = 'Area must be between 100 and 10000 sqft.'
    else:
        data['area'] = area

    year_built = get_int('year_built')
    current_year = datetime.utcnow().year
    if year_built is None or year_built < 1950 or year_built > current_year:
        errors['year_built'] = f'Year built must be between 1950 and {current_year}.'
    else:
        data['year_built'] = year_built

    bedrooms = get_int('bedrooms')
    if bedrooms is None or bedrooms < 1 or bedrooms > 10:
        errors['bedrooms'] = 'Bedrooms must be between 1 and 10.'
    else:
        data['bedrooms'] = bedrooms

    bathrooms = get_int('bathrooms')
    if bathrooms is None or bathrooms < 1 or bathrooms > 10:
        errors['bathrooms'] = 'Bathrooms must be between 1 and 10.'
    else:
        data['bathrooms'] = bathrooms

    floors = get_int('floors')
    if floors is None or floors < 1 or floors > 5:
        errors['floors'] = 'Floors must be between 1 and 5.'
    else:
        data['floors'] = floors

    parking = get_int('parking')
    if parking is None or parking < 0 or parking > 5:
        errors['parking'] = 'Parking must be between 0 and 5.'
    else:
        data['parking'] = parking


    location = (form.get('location') or '').strip()
    # For ML models trained with numeric location encodings.
    # Keep it numeric-like.
    try:
        location_val = float(location)
        data['location'] = location_val
    except Exception:
        errors['location'] = 'Location selection is required.'

    return errors, data


@app.route('/prediction', methods=['GET', 'POST'])
@login_required
def prediction():
    user_id = session['user_id']

    locations = [
        {'value': 0, 'label': 'Mumbai'},
        {'value': 1, 'label': 'Delhi'},
        {'value': 2, 'label': 'Bangalore'},
        {'value': 3, 'label': 'Hyderabad'},
        {'value': 4, 'label': 'Chennai'},
        {'value': 5, 'label': 'Pune'},
        {'value': 6, 'label': 'Kolkata'},
        {'value': 7, 'label': 'Ahmedabad'},
    ]


    errors = {}
    result = None
    last_error = None

    if request.method == 'POST':
        errors, data = validate_prediction_inputs(request.form)

        if errors:
            flash('Please correct the highlighted fields.', 'warning')
        else:
            if MODEL is None:
                last_error = (
                    "Machine Learning model is not loaded.\n"
                    "Please place model.pkl in the project root folder."
                )
                flash('Machine Learning model is not loaded.', 'danger')

            else:
                # Always show a result (ML preferred, formula fallback).
                # City multipliers (fallback formula)
                location_multipliers = {
                    'Mumbai': 2.5,
                    'Delhi': 2.2,
                    'Bangalore': 2.0,
                    'Hyderabad': 1.8,
                    'Chennai': 1.7,
                    'Pune': 1.6,
                    'Kolkata': 1.4,
                    'Ahmedabad': 1.3,
                }

                # Map location numeric code back to a city label for display.
                location_label = None
                try:
                    for loc in locations:
                        if float(loc['value']) == float(data['location']):
                            location_label = loc['label']
                            break
                except Exception:
                    location_label = None

                location_label = location_label or 'Unknown'
                location_multiplier = location_multipliers.get(location_label, 1.0)

                # Fallback “beginner-friendly” formula (as requested)
                # Note: kitchen/dining/sitting hall are not collected in current UI, so they are treated as 0.
                area = float(data['area'])
                bedrooms = float(data['bedrooms'])
                bathrooms = float(data['bathrooms'])
                floors = float(data['floors'])
                parking = float(data['parking'])

                kitchen = 0
                sitting_hall = 0
                dining_hall = 0

                base_price = (
                    (area * 5000)
                    + (bedrooms * 100000)
                    + (bathrooms * 50000)
                    + (kitchen * 40000)
                    + (sitting_hall * 60000)
                    + (dining_hall * 50000)
                    + (floors * 75000)
                    + (parking * 25000)
                )
                predicted_price_fallback = base_price * location_multiplier

                predicted_price = predicted_price_fallback
                confidence = None

                # If ML model is available, try it and override fallback.
                try:
                    features = [
                        data['area'],
                        data['bedrooms'],
                        data['bathrooms'],
                        data['floors'],
                        data['parking'],
                        data['location'],
                        data['year_built'],
                    ]
                    import numpy as np

                    X = np.array(features, dtype=float).reshape(1, -1)
                    predicted = MODEL.predict(X)
                    predicted_price = float(predicted[0])

                    if hasattr(MODEL, 'predict_proba'):
                        try:
                            proba = MODEL.predict_proba(X)
                            confidence = float(np.max(proba)) * 100
                        except Exception:
                            confidence = None
                except Exception as e:
                    # Keep fallback result, but surface a friendly note.
                    last_error = f"Model prediction failed, using formula. ({e})"

                result = {
                    'formatted_price': format_indian_rupees(predicted_price),
                    'confidence': (round(confidence, 2) if confidence is not None else None),
                    'location': data['location'],
                    'location_label': location_label,
                    'year_built': data['year_built'],
                    'area': data['area'],
                    'bedrooms': data['bedrooms'],
                    'bathrooms': data['bathrooms'],
                    'predicted_price_raw': predicted_price,
                }

                # Store in DB
                with connect_db(DB_FILE) as conn:
                    conn.execute(
                        """
                        INSERT INTO predictions (user_id, area, bedrooms, bathrooms, floors, parking, location, year_built, predicted_price, confidence, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            user_id,
                            data['area'],
                            data['bedrooms'],
                            data['bathrooms'],
                            data['floors'],
                            data['parking'],
                            data['location'],
                            data['year_built'],
                            predicted_price,
                            result['confidence'],
                            now_iso(),
                        ),
                    )
                    conn.commit()


    return render_template(
        'prediction.html',
        result=result,
        errors=errors,
        locations=locations,
        last_error=last_error,
    )


@app.route('/history', methods=['GET'])
@login_required
def history():
    user_id = session['user_id']
    q = (request.args.get('q') or '').strip()

    conn = connect_db(DB_FILE)

    params = [user_id]
    sql = "SELECT * FROM predictions WHERE user_id = ?"

    if q:
        # Basic search: match id/location/year_built
        # Special handling: if q looks like a year (e.g. 2018 or 18), also try year-1900
        # because the app may store user year input relative to 1900 depending on model/training.
        like = f"%{q}%"

        # Try numeric year transforms
        q_year = None
        try:
            q_year = int(float(q))
        except Exception:
            q_year = None

        candidates = [like, like, like]
        extra_pred = ""
        extra_params = []

        if q_year is not None:
            # If the UI/server user types 2018, and the dataset stored 118 (2018-1900),
            # then year_plus (2018+1900) won't help, but year_minus (2018-1900) will.
            # Conversely, if user types 18 and dataset stored 18, then year_plus (18+1900) helps.
            year_plus = q_year + 1900
            year_minus = q_year - 1900
            extra_pred = " OR year_built = ? OR year_built = ?"
            extra_params = [year_plus, year_minus]

        sql += " AND (CAST(id AS TEXT) LIKE ? OR CAST(location AS TEXT) LIKE ? OR CAST(year_built AS TEXT) LIKE ?)" + extra_pred
        params.extend(candidates)
        params.extend(extra_params)

    sql += " ORDER BY id DESC LIMIT 200"
    rows = conn.execute(sql, tuple(params)).fetchall()

    predictions = []
    for r in rows:
        confidence = r['confidence']
        predictions.append(
            {
                'id': r['id'],
                'area': r['area'],
                'bedrooms': r['bedrooms'],
                'bathrooms': r['bathrooms'],
                'floors': r['floors'],
                'parking': r['parking'],
                'location': r['location'],
                'location_label': (
                    {
                        0: 'Mumbai',
                        1: 'Delhi',
                        2: 'Bangalore',
                        3: 'Hyderabad',
                        4: 'Chennai',
                        5: 'Pune',
                        6: 'Kolkata',
                        7: 'Ahmedabad',
                    }.get(int(r['location']))
                    if r['location'] is not None
                    else None
                ),
                'year_built': r['year_built'],
                'predicted_price_raw': r['predicted_price'],
                'formatted_price': format_indian_rupees(r['predicted_price']),
                'confidence': confidence,
                'created_at': r['created_at'],
            }
        )

    return render_template('history.html', predictions=predictions, q=q)


@app.route('/prediction/<int:prediction_id>')
@login_required
def prediction_detail(prediction_id: int):
    user_id = session['user_id']
    conn = connect_db(DB_FILE)
    row = conn.execute(
        "SELECT * FROM predictions WHERE id = ? AND user_id = ?",
        (prediction_id, user_id),
    ).fetchone()
    if row is None:
        abort(404)

    p = dict(row)
    # enrich
    p['formatted_price'] = format_indian_rupees(row['predicted_price'])
    return render_template('prediction_detail.html', p=p)


@app.route('/prediction/<int:prediction_id>/delete', methods=['POST'])
@login_required
def delete_prediction(prediction_id: int):
    user_id = session['user_id']
    conn = connect_db(DB_FILE)
    with conn:
        conn.execute("DELETE FROM predictions WHERE id = ? AND user_id = ?", (prediction_id, user_id))
        conn.commit()
    flash('Prediction deleted.', 'success')
    return redirect(url_for('history'))


@app.route('/profile')
@login_required
def profile():
    user_id = session['user_id']
    conn = connect_db(DB_FILE)
    row = conn.execute("SELECT id, username FROM users WHERE id = ?", (user_id,)).fetchone()
    if row is None:
        flash('User not found.', 'danger')
        return redirect(url_for('home'))
    return render_template('profile.html', user=row)


@app.errorhandler(404)
def page_not_found(e):
    return render_template('404.html'), 404


@app.errorhandler(500)
def server_error(e):
    return render_template('500.html'), 500


if __name__ == '__main__':
    app.run(debug=True)

