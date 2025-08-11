from tastytrade_sdk import Tastytrade
from tastytrade_sdk.api import HttpError

tasty = Tastytrade(api_base_url='api.cert.tastyworks.com')

try:
    tasty.login(
        login='babaallphotos@gmail.com',
        password='YashikaGogia@5678'
    )

    # This will return a dict on success, or raise HttpError on failure
    result = tasty.api.post('/sessions/validate')
    print("✅ Login successful!")

    # Optional: Get customer info
    customer = tasty.api.get('/customers/me')
    print("👤 Customer:", customer['data'])

except HttpError as e:
    print("❌ API Error:", str(e))
except Exception as e:
    print("💥 General Error:", str(e))
finally:
    try:
        tasty.logout()
        print("👋 Logged out.")
    except:
        pass