"""Optional Playwright browser check of both live Gradio→FastAPI forms."""
import json
from pathlib import Path

from playwright.sync_api import sync_playwright, expect

ROOT = Path(__file__).resolve().parents[1]


def main():
    output = ROOT / "outputs/serving"
    expected = json.loads((output / "smoke_test.json").read_text())["predictions"]
    checks = {}
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 1100}, color_scheme="light")
        page.goto("http://127.0.0.1:7860", wait_until="domcontentloaded")
        expect(page.get_by_role("heading", name="Healthcare Model Lab", exact=True)).to_be_visible()
        for task, tab, button in (("risk", "Visit risk", "Predict risk"), ("claim", "Claim outcome", "Predict claim")):
            page.get_by_role("tab", name=tab, exact=True).click()
            page.get_by_role("button", name=button, exact=True).click()
            prediction = page.get_by_role("textbox", name="Predicted outcome", exact=True)
            expect(prediction).to_have_value(expected[task]["prediction"], timeout=30000)
            probability = page.get_by_role("textbox", name="Probability of predicted class", exact=True)
            expect(probability).to_have_value(f"{expected[task]['confidence']:.1%}")
            # Values can arrive just before Gradio clears its loading fade.
            page.wait_for_function("""element => {
                for (let node = element; node; node = node.parentElement) {
                    if (Number(getComputedStyle(node).opacity) < 0.99) return false;
                }
                return true;
            }""", arg=prediction.element_handle(), timeout=10000)
            page.screenshot(path=str(output / f"gradio-{task}.png"), full_page=True)
            checks[task] = {"prediction": prediction.input_value(), "confidence": probability.input_value(),
                            "matches_api": True, "screenshot": f"gradio-{task}.png"}
        browser.close()
    (output / "browser_test.json").write_text(json.dumps(checks, indent=2) + "\n")
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
