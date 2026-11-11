# Local datasets

Put downloaded datasets in this directory. Dataset files are excluded from Git
and Docker builds, so they stay on your machine and do not increase the size of
the repository or application image. Keep this README tracked and do not add
dataset files to Git.

For a Kaggle dataset, configure the Kaggle CLI credentials on your machine,
then download the dataset into this directory from the repository root:

```bash
kaggle datasets download -d <owner>/<dataset-slug> -p data
```

Replace `<owner>/<dataset-slug>` with the dataset's identifier from its Kaggle
URL. If Kaggle downloads a ZIP file, extract it under `data/`. In notebooks,
load files using paths such as `data/<filename>.csv`, starting Jupyter from the
repository root.
