# GitHub Publish Checklist

Use this before pushing the repository to `https://github.com/Acoustasonic/PRML.git`.

## File Structure

- [x] Course materials are ordered under `01_course_materials/`.
- [x] Assignments are ordered under `02_programming_assignments/`.
- [x] Final project is isolated under `03_final_project/`.
- [x] Review notes are under `04_docs/`.
- [x] Original zip archives are under `99_original_archives/` and ignored by Git.

## Privacy and Publishing

- [x] Report PDFs are ignored by Git by default because they contain student ID text.
- [ ] Confirm course slides and datasets can be published publicly.
- [ ] Confirm the CUB-200 course download link is allowed to appear in a public repository.
- [x] Remove personal ID from visible file names.
- [x] Ignore raw zip files, caches, checkpoints, and data images.

## Reproducibility

- [x] Add `requirements.txt`.
- [x] Add data layout docs for final project.
- [x] Document that task 1 is Softmax Regression, not SVM.
- [x] Extract the final notebook into Python modules under `src/`.
- [ ] If time permits, add a true SVM baseline for final project task 1 or change all task text to Softmax Regression.

## Suggested Git Commands

```bash
git init
git branch -M main
git remote add origin https://github.com/Acoustasonic/PRML.git
git add README.md .gitignore requirements.txt 01_course_materials 02_programming_assignments 03_final_project 04_docs
git commit -m "Organize PRML coursework portfolio"
git push -u origin main
```

Before pushing, run:

```bash
git status --short
git diff --cached --stat
```
