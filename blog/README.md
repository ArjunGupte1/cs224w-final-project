# CS224W Final Blog Post — Collaborative Editing & Medium Export Guide

- **Canonical Markdown file (edit this together!):** [`blog/medium_draft.md`](./medium_draft.md)
  - All 9 figures use relative repo paths (`figures/*.png` and `../artifacts/.../*.png`), so **GitHub renders every image, table, collapsible `<details>` primer, code block, and `$...$` / `$$...$$` equation directly in the browser**!
  - Anyone can edit straight in GitHub's web editor (press `.` on GitHub to open `github.dev` VS Code in the browser, or click the pencil icon on `blog/medium_draft.md`).

## After You Finish Editing `blog/medium_draft.md` -> Regenerate Medium HTML in 1 Command

Medium's editor strips Markdown pipe tables, `<details>` tags, and raw LaTeX. Run:

```bash
# 1. (Only if you edited numbers inside one of the 5 Markdown tables) re-render the PNG tables:
python3 blog/make_table_images.py

# 2. Rebuild blog/medium_import.html (converts <details> -> blockquotes, tables -> PNGs, LaTeX -> Unicode):
python3 blog/build_medium_html.py
```

*(Or just ping Mridul's Lor agent after pushing your edits to GitHub, and it will re-sync `https://mridulag-cs224w-blog-preview.static.hf.space/index.html` in 10 seconds for 1-click import at `https://medium.com/p/import`!)*
