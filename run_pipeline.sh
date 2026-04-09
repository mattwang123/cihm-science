#!/bin/bash

# Exit immediately if a command exits with a non-zero status
set -e

echo "==========================================="
echo "Pipeline Phase 1: Data Preprocessing"
echo "==========================================="
python preprocess.py

echo "==========================================="
echo "Pipeline Phase 2: Topic Modeling"
echo "==========================================="
python topic_modeling.py

echo "==========================================="
echo "Pipeline Phase 3: Semantic Tracking"
echo "==========================================="
python semantic_tracking.py

echo "==========================================="
echo "Pipeline Phase 4: Visualizations"
echo "==========================================="
python visualizations.py

echo "==========================================="
echo "All steps completed successfully!"
echo "==========================================="
