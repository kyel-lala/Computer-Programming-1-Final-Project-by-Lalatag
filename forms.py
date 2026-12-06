from flask_wtf import FlaskForm
from wtforms import StringField, PasswordField, SubmitField
from wtforms.validators import InputRequired, Email, Length, EqualTo


class RegisterForm(FlaskForm):
    """Validated account registration form with password confirmation."""
    full_name = StringField(
        'Full Name',
        validators=[InputRequired(message='Full name is required.'), Length(min=2, max=120)]
    )
    email = StringField(
        'Institutional or Personal Email',
        validators=[InputRequired(message='Email is required.'), Email(message='Enter a valid email address.')]
    )
    password = PasswordField(
        'Password',
        validators=[
            InputRequired(message='Password is required.'),
            Length(min=6, max=128, message='Password must be at least 6 characters long.')
        ]
    )
    confirm_password = PasswordField(
        'Confirm Password',
        validators=[
            InputRequired(message='Please confirm your password.'),
            EqualTo('password', message='Passwords do not match.')
        ]
    )
    submit = SubmitField('Create Researcher Account')


class LoginForm(FlaskForm):
    """Validated sign-in form."""
    email = StringField(
        'Email Address',
        validators=[InputRequired(message='Email is required.'), Email(message='Enter a valid email address.')]
    )
    password = PasswordField(
        'Password',
        validators=[InputRequired(message='Password is required.')]
    )
    submit = SubmitField('Sign In to Dashboard')


class LogoutForm(FlaskForm):
    """CSRF-protected POST form for ending an authenticated session."""
    submit = SubmitField('Sign Out')


class RunPipelineForm(FlaskForm):
    """CSRF-protected POST form to trigger/refresh the data analytics pipeline."""
    submit = SubmitField('Run / Refresh Analysis Pipeline')
