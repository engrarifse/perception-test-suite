# Perception test suite

Automated tests for a camera object detector that finds pedestrians and vehicles. The detector is a public pretrained model (YOLOX-tiny). This project is about testing it.

I build this project step by step with the help of AI tools.

## Why I made it

I have tested ADAS cameras, radar and medical imaging systems. A question that kept coming back was how well a perception model holds up outside its test data. This project measures that for one public model, with fixed requirements and tests that can be repeated.

## What is tested

| Area | Question | File |
|---|---|---|
| Data | Does every label have an image? Are the boxes valid? | tests/test_data.py |
| Metrics | Are overlap, recall and precision calculated correctly? | tests/test_metrics.py |
| Accuracy | Does the detector meet PER-001 to PER-004? | tests/test_detector.py |
| Robustness | How much gets worse at night, in fog, rain, blur, noise, low sun and with a dirty lens? | tests/test_detector.py |
| Performance | Is one image processed in 200 ms or less? | tests/test_detector.py |
| Regression | Is a new version worse than the saved baseline? | tests/test_detector.py |

The requirements and their limits are in `requirements_perception.yaml`. The test names contain the requirement ID.

## Results

213 pedestrians at least 24 pixels high. Recall is the share of real pedestrians that were found. Precision is the share of detections that were correct.

| Condition | Recall | Precision | Recall lost | Limit 0.10 |
|---|---|---|---|---|
| normal | 0.746 | 0.824 | | |
| dirty lens | 0.714 | 0.831 | 0.03 | met |
| fog | 0.695 | 0.822 | 0.05 | met |
| low sun | 0.690 | 0.831 | 0.06 | met |
| rain | 0.667 | 0.845 | 0.08 | met |
| night | 0.624 | 0.811 | 0.12 | not met |
| noise | 0.601 | 0.859 | 0.15 | not met |
| motion blur | 0.474 | 0.815 | 0.27 | not met |

Findings

1. Night, noise and motion blur do not meet the requirement. The limits were set before the first run and were not changed afterwards. These tests are marked as known findings (xfail), so the build stays usable and the problem stays visible.
2. Two label files in the public dataset have no image: 000000000656 and 000000000659.

## Run it on Windows

Install Python 3.12 from python.org, open a terminal in this folder and run:

    py -m venv .venv
    .venv\Scripts\python -m pip install -r requirements.txt
    .venv\Scripts\python scripts\download_data.py
    .venv\Scripts\python -m pytest --html=reports/report.html --self-contained-html

The download is about 27 MB. Expected result: 31 passed, 3 xfailed.

To get the table and pictures of missed pedestrians (red box = missed, green box = found):

    .venv\Scripts\python scripts\make_report.py

Only the fast tests: `.venv\Scripts\python -m pytest -m unit`

`Jenkinsfile` and `azure-pipelines.yml` run the same steps.

## Limits of this project

- The images are everyday photos. Many show no street, and a person label can be only a hand or an arm.
- The images come from the COCO training set, and the detector was trained on COCO. Accuracy on new images will probably be lower.
- Night, fog, rain and the other conditions are simulated on normal photos. They do not replace real recordings.
- There are only 18 vehicles, so the vehicle numbers are rough. They are not part of the robustness limits or the baseline.
- The requirements are examples and do not come from a real vehicle project or a safety standard.
- Speed depends on the computer.

## Sources

- Model: YOLOX-tiny, github.com/Megvii-BaseDetection/YOLOX
- Images and labels: COCO128, from github.com/ultralytics/assets

Model and images are downloaded by the script and are not stored in this repository, because they have their own licences.

## Author

Md Arifur Rahman, test engineer in Erlangen, Germany. ISTQB Certified Tester, Foundation Level. My work experience is in automotive and medical validation and in Python test automation.
