# SPARKNLP-1436 spot-check helpers

Files the SPARKNLP-1436 Colab spot check downloads with wget.

- `tools/`: the code that built the slow-test inventory table, plus `spot/colab.py`, which runs the checks.
- `recorder/`: a small Scala class that stands in for Spark NLP's model downloader. It writes down which upload
  each `pretrained()` call picks and stops the download. `recorder_2.12.jar` is built from these two files
  against the published spark-nlp_2.12 named in `project.scala`, the version the notebook installs.
- `data/calls.jsonl`: every model call the slow tests make. `data/part_b_plan.json`: the models Part B downloads.
