import os
import re
import base64
import subprocess
import markdown

HERE = os.path.dirname(os.path.abspath(__file__))
EDGE_PATH = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"

def embed_images(text):
    for i in range(1, 5):
        img_name = f"figure_{i}.png"
        img_path = os.path.join(HERE, img_name)
        if os.path.exists(img_path):
            with open(img_path, "rb") as f:
                b64 = base64.b64encode(f.read()).decode("utf-8")
            data_uri = f"data:image/png;base64,{b64}"
            text = text.replace(f'src="{img_name}"', f'src="{data_uri}"')
            text = text.replace(f'({img_name})', f'({data_uri})')
    return text

def create_html(md_filename, title, is_chinese=False):
    md_path = os.path.join(HERE, md_filename)
    with open(md_path, "r", encoding="utf-8") as f:
        raw_text = f.read()

    # Pre-embed images
    processed_text = embed_images(raw_text)

    # Convert to HTML
    html_body = markdown.markdown(processed_text, extensions=['tables', 'fenced_code'])

    font_family = (
        '"Noto Serif CJK SC", "Source Han Serif SC", "SimSun", "Songti SC", STSong, serif'
        if is_chinese else
        '"Times New Roman", Times, "Nimbus Roman No9 L", Georgia, serif'
    )

    css = f"""
    @page {{
        size: A4;
        margin: 20mm 18mm 22mm 18mm;
        @bottom-center {{
            content: counter(page);
            font-size: 9pt;
            font-family: {font_family};
        }}
    }}
    body {{
        font-family: {font_family};
        font-size: 10pt;
        line-height: 1.5;
        color: #111;
        background: #fff;
        margin: 0;
        padding: 0;
        text-align: justify;
    }}
    h1 {{
        font-size: 18pt;
        line-height: 1.25;
        text-align: center;
        margin-top: 0;
        margin-bottom: 12px;
        font-weight: bold;
    }}
    h2 {{
        font-size: 12pt;
        border-bottom: 1px solid #333;
        padding-bottom: 3px;
        margin-top: 22px;
        margin-bottom: 8px;
        font-weight: bold;
        break-after: avoid;
    }}
    h3 {{
        font-size: 10.5pt;
        margin-top: 14px;
        margin-bottom: 6px;
        font-weight: bold;
        font-style: italic;
        break-after: avoid;
    }}
    p {{
        margin-top: 0;
        margin-bottom: 8px;
        text-indent: 1.5em;
    }}
    blockquote, .abstract-box {{
        margin: 12px 20px;
        padding: 8px 14px;
        background: #fdfdfd;
        border-left: 3px solid #222;
        font-size: 9.5pt;
    }}
    table {{
        width: 100%;
        border-collapse: collapse;
        margin: 14px 0;
        font-size: 8.5pt;
        line-height: 1.35;
        break-inside: avoid;
    }}
    th {{
        border-top: 1.5px solid #000;
        border-bottom: 1px solid #000;
        padding: 6px 4px;
        font-weight: bold;
        text-align: center;
    }}
    td {{
        padding: 5px 4px;
        border-bottom: 0.5px solid #ddd;
        text-align: center;
    }}
    tr:last-child td {{
        border-bottom: 1.5px solid #000;
    }}
    img {{
        max-width: 95%;
        height: auto;
        display: block;
        margin: 10px auto;
        break-inside: avoid;
    }}
    div[style*="text-align: center"] {{
        break-inside: avoid;
        margin: 14px 0;
    }}
    div[style*="text-align: center"] p {{
        text-indent: 0;
        font-size: 8.5pt;
    }}
    code {{
        font-family: Consolas, monospace;
        font-size: 8.5pt;
        background: #f4f4f4;
        padding: 1px 3px;
    }}
    pre {{
        background: #f8f8f8;
        border: 1px solid #e0e0e0;
        padding: 8px;
        font-size: 8pt;
        overflow-x: auto;
        break-inside: avoid;
    }}
    ul, ol {{
        margin-top: 0;
        margin-bottom: 8px;
        padding-left: 2em;
    }}
    li {{
        margin-bottom: 4px;
    }}
    hr {{
        border: 0;
        border-top: 0.5px solid #ccc;
        margin: 18px 0;
    }}
    """

    mathjax_config = """
    <script>
    window.MathJax = {
      tex: {
        inlineMath: [['$', '$'], ['\\\\(', '\\\\)']],
        displayMath: [['$$', '$$'], ['\\\\[', '\\\\]']]
      },
      svg: { fontCache: 'global' }
    };
    </script>
    <script id="MathJax-script" async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-svg.js"></script>
    """

    html = f"""<!DOCTYPE html>
    <html lang="{'zh-CN' if is_chinese else 'en'}">
    <head>
    <meta charset="utf-8">
    <title>{title}</title>
    {mathjax_config}
    <style>
    {css}
    </style>
    </head>
    <body>
    {html_body}
    </body>
    </html>
    """
    return html

def build_pdf_file(html_path, pdf_path):
    cmd = [
        EDGE_PATH,
        "--headless=new",
        "--disable-gpu",
        "--run-all-compositor-stages-before-draw",
        "--virtual-time-budget=5000",
        f"--print-to-pdf={pdf_path}",
        html_path
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(f"Error printing {html_path}: {res.stderr}")
    else:
        print(f"Generated {os.path.basename(pdf_path)}: {os.path.getsize(pdf_path)} bytes")

def main():
    print("Building English manuscript PDF...")
    en_html = create_html(
        "manuscript_en_ral.md",
        "Reusing Task-Trained Visual Representations for Compact Visuomotor Policies",
        is_chinese=False
    )
    en_html_path = os.path.join(HERE, "manuscript_en_ral.html")
    with open(en_html_path, "w", encoding="utf-8") as f:
        f.write(en_html)
    en_pdf_path = os.path.join(HERE, "manuscript_en_ral.pdf")
    build_pdf_file(en_html_path, en_pdf_path)

    print("\nBuilding Chinese manuscript PDF...")
    zh_html = create_html(
        "manuscript_zh_ral.md",
        "重用任务训练视觉表征构建紧凑型视觉运动策略",
        is_chinese=True
    )
    zh_html_path = os.path.join(HERE, "manuscript_zh_ral.html")
    with open(zh_html_path, "w", encoding="utf-8") as f:
        f.write(zh_html)
    zh_pdf_path = os.path.join(HERE, "manuscript_zh_ral.pdf")
    build_pdf_file(zh_html_path, zh_pdf_path)

    print("\nBoth PDFs built successfully!")

if __name__ == "__main__":
    main()
