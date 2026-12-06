"""
Computer Programming 1 Final Project — Engineering Data Analytics Web Application
Topic ID: AUT-03 (GPS Drift Anomalies in Autonomous Waypoint-Guided UAV Telemetry)
Author: Ezekiel M. Lalatag (TUPM-26-7887, BSEE 1-C)
"""

import os
import json
import secrets
import pandas as pd
from dotenv import load_dotenv
from flask import (
    Flask, render_template, redirect, url_for,
    flash, send_from_directory, abort, request
)
from flask_login import (
    LoginManager, login_user, login_required,
    logout_user, current_user
)
from flask_wtf.csrf import CSRFProtect
from werkzeug.security import generate_password_hash, check_password_hash

from models import db, User, AnalysisRun
from forms import RegisterForm, LoginForm, LogoutForm, RunPipelineForm
from analysis.pipeline import run_full_pipeline, PipelineValidationError

load_dotenv()

app = Flask(__name__, instance_relative_config=True)

env_secret = os.environ.get('FLASK_SECRET_KEY')
if not env_secret:
    env_secret = secrets.token_hex(32)
    print('WARNING: FLASK_SECRET_KEY not set in environment; generated ephemeral session key.')

app.config['SECRET_KEY'] = env_secret
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///' + os.path.join(app.instance_path, 'app.db')
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['SESSION_COOKIE_HTTPONLY'] = True
app.config['SESSION_COOKIE_SAMESITE'] = 'Lax'

csrf = CSRFProtect(app)
db.init_app(app)

login_manager = LoginManager(app)
login_manager.login_view = 'login'
login_manager.login_message = 'Please sign in with your researcher account to access protected telemetry views.'
login_manager.login_message_category = 'warning'


@login_manager.user_loader
def load_user(user_id: str):
    return db.session.get(User, int(user_id))


@app.context_processor
def inject_global_forms():
    return {
        'logout_form': LogoutForm(),
        'project_meta': {
            'topic_id': 'AUT-03',
            'pillar': 'Autonomous Systems and Robotics',
            'title': 'GPS Drift Anomalies in Autonomous Waypoint-Guided UAV Telemetry',
            'author': 'Ezekiel M. Lalatag',
            'student_no': 'TUPM-26-7887',
            'section': 'BSECE 1-C',
        }
    }


def load_cached_results() -> dict | None:
    cleaning_path = os.path.join('outputs', 'tables', 'cleaning_summary.json')
    stats_path = os.path.join('outputs', 'tables', 'summary_statistics.json')
    cleaned_csv = os.path.join('data', 'uav_waypoint_telemetry_cleaned.csv')

    if os.path.exists(cleaning_path) and os.path.exists(stats_path) and os.path.exists(cleaned_csv):
        with open(cleaning_path, 'r', encoding='utf-8') as f1:
            cleaning_report = json.load(f1)
        with open(stats_path, 'r', encoding='utf-8') as f2:
            analytics = json.load(f2)
        preview_df = pd.read_csv(cleaned_csv).head(15)
        return {
            'cleaning_report': cleaning_report,
            'analytics': analytics,
            'preview_rows': preview_df.to_dict(orient='records'),
        }
    return None


@app.route('/')
def home():
    return render_template('home.html')


@app.route('/methodology')
def methodology():
    return render_template('methodology.html')


@app.route('/register', methods=['GET', 'POST'])
def register():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))

    form = RegisterForm()
    if form.validate_on_submit():
        normalized_email = form.email.data.lower().strip()
        existing = User.query.filter_by(email=normalized_email).first()
        if existing:
            flash('An account with that email already exists. Please sign in or use another email.', 'danger')
            return render_template('register.html', form=form)

        hashed_pw = generate_password_hash(form.password.data)
        new_user = User(
            full_name=form.full_name.data.strip(),
            email=normalized_email,
            password=hashed_pw
        )
        db.session.add(new_user)
        db.session.commit()
        flash('Registration successful! Sign in below to access the AUT-03 Research Dashboard.', 'success')
        return redirect(url_for('login'))

    return render_template('register.html', form=form)


@app.route('/login', methods=['GET', 'POST'])
def login():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))

    form = LoginForm()
    if form.validate_on_submit():
        normalized_email = form.email.data.lower().strip()
        user = User.query.filter_by(email=normalized_email).first()
        if user and check_password_hash(user.password, form.password.data):
            login_user(user)
            flash(f'Welcome back, {user.full_name}. Authenticated session started.', 'success')
            next_page = request.args.get('next')
            return redirect(next_page or url_for('dashboard'))
        flash('Invalid email address or password. Please verify your credentials.', 'danger')

    return render_template('login.html', form=form)


@app.route('/logout', methods=['GET', 'POST'])
def logout():
    if request.method == 'POST':
        form = LogoutForm()
        if form.validate_on_submit() and current_user.is_authenticated:
            user_name = current_user.full_name
            logout_user()
            return render_template('logout.html', signed_out_user=user_name)
    if current_user.is_authenticated:
        flash('Use the Sign Out button in the navigation bar to securely close your session.', 'warning')
        return redirect(url_for('dashboard'))
    return redirect(url_for('login'))


@app.route('/dashboard', methods=['GET'])
@login_required
def dashboard():
    run_form = RunPipelineForm()
    results = load_cached_results()
    if results is None:
        try:
            results = run_full_pipeline()
        except PipelineValidationError as exc:
            flash(f'Pipeline validation error: {exc}', 'danger')
            results = None

    recent_runs = AnalysisRun.query.order_by(AnalysisRun.ran_at.desc()).limit(5).all()
    return render_template(
        'dashboard.html',
        results=results,
        run_form=run_form,
        recent_runs=recent_runs
    )


@app.route('/run-analysis', methods=['POST'])
@login_required
def run_analysis():
    form = RunPipelineForm()
    if not form.validate_on_submit():
        flash('Invalid request token while triggering pipeline.', 'danger')
        return redirect(url_for('dashboard'))

    try:
        results = run_full_pipeline()
        report = results['cleaning_report']
        run_record = AnalysisRun(
            topic_id='AUT-03',
            dataset_name='UAV Telemetry Dataset with Waypoint Navigation (Zenodo 15912415)',
            filter_spec=report['unique_filter'],
            raw_rows=report['standardization']['raw_row_count'],
            cleaned_rows=report['cleaning']['final_cleaned_rows'],
            execution_ms=report['execution_ms'],
            triggered_by=current_user.email
        )
        db.session.add(run_record)
        db.session.commit()
        flash(
            f"Pipeline completed in {report['execution_ms']} ms: "
            f"{report['cleaning']['final_cleaned_rows']} cleaned observations analyzed.",
            'success'
        )
    except PipelineValidationError as exc:
        flash(f'Data pipeline error handled safely: {exc}', 'danger')
    except Exception as exc:
        flash(f'Unexpected processing error: {exc}', 'danger')

    return redirect(url_for('dashboard'))


@app.route('/dataset')
@login_required
def dataset_view():
    results = load_cached_results()
    if results is None:
        results = run_full_pipeline()
    return render_template('dataset.html', results=results)


ALLOWED_STATIC_OUTPUTS = {
    'fig1_position_scatter.png',
    'fig2_error_distribution.png',
    'fig3_hdop_drift_heatmap.png',
}

ALLOWED_ANIMATION_OUTPUTS = {
    'anim1_waypoint_trajectory.html',
    'anim2_cumulative_drift_window.html',
}


@app.route('/outputs/static/<path:filename>')
@login_required
def protected_static_output(filename: str):
    if filename not in ALLOWED_STATIC_OUTPUTS:
        abort(404)
    return send_from_directory(os.path.join(app.root_path, 'outputs', 'static'), filename)


@app.route('/outputs/animations/<path:filename>')
@login_required
def protected_animation_output(filename: str):
    if filename not in ALLOWED_ANIMATION_OUTPUTS:
        abort(404)
    return send_from_directory(os.path.join(app.root_path, 'outputs', 'animations'), filename)


@app.errorhandler(404)
def not_found_error(_err):
    flash('The requested page or protected artifact was not found.', 'warning')
    return redirect(url_for('home'))


@app.errorhandler(500)
def internal_error(_err):
    db.session.rollback()
    flash('An internal server error was safely intercepted. Please try again.', 'danger')
    return redirect(url_for('home'))


def init_database():
    os.makedirs(app.instance_path, exist_ok=True)
    with app.app_context():
        db.create_all()


if __name__ == '__main__':
    init_database()
    debug_flag = os.environ.get('FLASK_DEBUG', '0') == '1'
    app.run(host='127.0.0.1', port=5000, debug=debug_flag)
