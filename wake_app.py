import os

from playwright.sync_api import sync_playwright

APP_URL = os.environ.get("STREAMLIT_APP_URL", "").strip()


def wake_up() -> None:
    if not APP_URL:
        raise SystemExit("STREAMLIT_APP_URL environment variable is not set.")
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        page.goto(APP_URL, timeout=60000)
        page.wait_for_timeout(5000)
        wake_button = page.locator("button:has-text('Yes, get this app back up!')")
        if wake_button.is_visible():
            wake_button.click()
            print("Wake-up button clicked. Waiting for app to boot...")
            page.wait_for_timeout(15000)
        else:
            print("App is already awake.")
        browser.close()


if __name__ == "__main__":
    wake_up()
