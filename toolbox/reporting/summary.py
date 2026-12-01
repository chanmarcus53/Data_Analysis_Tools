def render_html(snapshot, path)
    # one self-contained .html file
    # static PNGs are embedded as base64, so the report can be emailed alone
    # interactive plotly charts are embedded as iframes or inline HTML

def render_excel(snapshot, path)
    # one sheet per section, same pattern as report.py and eda.py

def export_summary(snapshot, output="html", path=None)
    # dispatcher, same pattern as report() and run_eda()