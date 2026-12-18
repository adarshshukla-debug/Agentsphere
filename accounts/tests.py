from django.contrib.auth import get_user_model
from django.test import TestCase
from django.urls import reverse

from rest_framework.test import APIClient


User = get_user_model()


class AccountAPITests(TestCase):
    """
    Tests registration, session authentication, and CSRF protection.
    """

    def setUp(self):
        """
        Run before every test.

        Each test gets a fresh client with CSRF checks enabled.
        """

        self.client = APIClient(enforce_csrf_checks=True)

        self.csrf_url = reverse("accounts:csrf")
        self.register_url = reverse("accounts:register")
        self.login_url = reverse("accounts:login")
        self.me_url = reverse("accounts:me")
        self.logout_url = reverse("accounts:logout")

        self.user_data = {
            "username": "adarsh",
            "email": "adarsh@example.com",
            "password": "MySecurePass@2026",
        }

    def get_csrf_token(self):
        """
        Request the CSRF endpoint and return the current CSRF cookie.
        """

        response = self.client.get(self.csrf_url)

        self.assertEqual(response.status_code, 200)
        self.assertIn("csrftoken", self.client.cookies)

        return self.client.cookies["csrftoken"].value

    def post_with_csrf(self, url, data, token=None):
        """
        Send a JSON POST request with a CSRF header.

        When no token is provided, read the client's current CSRF cookie.
        """

        if token is None:
            token = self.client.cookies["csrftoken"].value

        return self.client.post(
            url,
            data,
            format="json",
            HTTP_X_CSRFTOKEN=token,
        )

    def create_user(self):
        """
        Create a user directly for login-related tests.
        """

        return User.objects.create_user(
            username=self.user_data["username"],
            email=self.user_data["email"],
            password=self.user_data["password"],
        )

    def login_user(self):
        """
        Log in through the actual login endpoint.

        This tests the real session creation path.
        """

        self.get_csrf_token()

        return self.post_with_csrf(
            self.login_url,
            {
                "username": self.user_data["username"],
                "password": self.user_data["password"],
            },
        )

    def test_csrf_endpoint_sets_cookie(self):
        response = self.client.get(self.csrf_url)

        self.assertEqual(response.status_code, 200)
        self.assertIn("csrftoken", self.client.cookies)

    def test_register_user_successfully(self):
        self.get_csrf_token()

        response = self.post_with_csrf(
            self.register_url,
            self.user_data,
        )

        self.assertEqual(response.status_code, 201)
        self.assertEqual(
            response.data["user"]["username"],
            self.user_data["username"],
        )

        user = User.objects.get(username=self.user_data["username"])

        # The stored value should not be the original plain-text password.
        self.assertNotEqual(user.password, self.user_data["password"])

        # Django should be able to verify the original password.
        self.assertTrue(user.check_password(self.user_data["password"]))

        # The API response must not expose a password field.
        self.assertNotIn("password", response.data["user"])

    def test_register_rejects_weak_password(self):
        self.get_csrf_token()

        response = self.post_with_csrf(
            self.register_url,
            {
                "username": "newuser",
                "email": "newuser@example.com",
                "password": "12345678",
            },
        )

        self.assertEqual(response.status_code, 400)
        self.assertIn("password", response.data)
        self.assertFalse(User.objects.filter(username="newuser").exists())

    def test_register_rejects_duplicate_username(self):
        self.create_user()
        self.get_csrf_token()

        response = self.post_with_csrf(
            self.register_url,
            {
                "username": self.user_data["username"],
                "email": "another@example.com",
                "password": "AnotherSecurePass@2026",
            },
        )

        self.assertEqual(response.status_code, 400)
        self.assertIn("username", response.data)

    def test_register_without_csrf_is_rejected(self):
        response = self.client.post(
            self.register_url,
            self.user_data,
            format="json",
        )

        self.assertEqual(response.status_code, 403)
        self.assertFalse(
            User.objects.filter(username=self.user_data["username"]).exists()
        )

    def test_login_without_csrf_is_rejected(self):
        self.create_user()

        response = self.client.post(
            self.login_url,
            {
                "username": self.user_data["username"],
                "password": self.user_data["password"],
            },
            format="json",
        )

        self.assertEqual(response.status_code, 403)

    def test_login_with_valid_credentials_creates_session(self):
        self.create_user()

        response = self.login_user()

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.data["user"]["username"],
            self.user_data["username"],
        )
        self.assertIn("sessionid", self.client.cookies)

        # A second request verifies that the session is usable.
        me_response = self.client.get(self.me_url)

        self.assertEqual(me_response.status_code, 200)
        self.assertEqual(
            me_response.data["username"],
            self.user_data["username"],
        )

    def test_login_with_wrong_password_is_rejected(self):
        self.create_user()
        self.get_csrf_token()

        response = self.post_with_csrf(
            self.login_url,
            {
                "username": self.user_data["username"],
                "password": "WrongPassword@123",
            },
        )

        self.assertEqual(response.status_code, 400)
        self.assertEqual(
            response.data["detail"],
            "Invalid username or password.",
        )

        # An unsuccessful login must not grant access.
        me_response = self.client.get(self.me_url)
        self.assertEqual(me_response.status_code, 403)

    def test_me_requires_authentication(self):
        response = self.client.get(self.me_url)

        self.assertEqual(response.status_code, 403)

    def test_logout_without_csrf_is_rejected(self):
        self.create_user()

        login_response = self.login_user()
        self.assertEqual(login_response.status_code, 200)

        # The session cookie exists, but no CSRF header is included.
        response = self.client.post(
            self.logout_url,
            {},
            format="json",
        )

        self.assertEqual(response.status_code, 403)

        # Rejected logout must not silently end the session.
        me_response = self.client.get(self.me_url)
        self.assertEqual(me_response.status_code, 200)

    def test_logout_with_csrf_ends_session(self):
        self.create_user()

        login_response = self.login_user()
        self.assertEqual(login_response.status_code, 200)

        # Read the current token from the cookie after login.
        # Django rotates the CSRF token during login.
        response = self.post_with_csrf(
            self.logout_url,
            {},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.data["message"],
            "Logout successful.",
        )

        me_response = self.client.get(self.me_url)
        self.assertEqual(me_response.status_code, 403)