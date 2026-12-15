"""CPU-only Gradio wrapper for the offline viewer. Run build.py before using."""
import html
from pathlib import Path
import gradio as gr

page=Path(__file__).with_name('MetSeg_Review.html').read_text(encoding='utf-8')
frame=('<iframe title="MetSeg comparison" sandbox="allow-scripts allow-popups" '
       'allow="fullscreen" style="display:block;width:100%;height:97dvh;min-height:650px;border:0" '
       'srcdoc="'+html.escape(page,quote=True)+'"></iframe>')
with gr.Blocks(title='MetSeg · Longitudinal review',analytics_enabled=False) as demo:
    gr.HTML(value=frame)
if __name__=='__main__':
    demo.launch()
