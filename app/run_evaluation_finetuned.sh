#!/bin/bash

# This script automates the VLLM model serving and evaluation workflow.

pkill -f "vllm serve"
echo "VLLM server processes terminated."
sleep 30

echo "Starting VLLM server for whisper-medium..."
# Step 1: Start the VLLM server for the whisper-medium-finetuned model on port 8002.
# The `nohup` command ensures the process continues to run after the terminal is closed.
nohup vllm serve tmp/models/whisper-medium-finetuned --port 8003 --tensor-parallel-size 2 > vllm_medium.log 2>&1 &

echo "Waiting 2 minutes for the VLLM medium server to initialize..."
# Step 2: Wait for 2 minutes (120 seconds) to allow the model to load.
sleep 120

echo "Running evaluation for the medium model..."
# Step 3: Run the evaluation script for the medium model.
env EVALUATION_MODEL_SIZES=medium-finetuned python -m app.training.evaluation

pkill -f "vllm serve"
echo "VLLM server processes terminated."
sleep 30


echo "Starting VLLM server for whisper-large-v2..."
# Step 4: Start the VLLM server for the whisper-large-v2-finetuned model on port 8004.
nohup vllm serve tmp/models/whisper-large-v2-finetuned --port 8004 --tensor-parallel-size 2 > vllm_large_v2.log 2>&1 &

echo "Waiting 2 minutes for the VLLM large-v2 server to initialize..."
# Step 5: Wait for 2 minutes (120 seconds) to allow the model to load.
sleep 120

echo "Running evaluation for the large-v2 model..."
# Step 6: Run the evaluation script for the large-v2 model.
env EVALUATION_MODEL_SIZES=large-v2-finetuned python -m app.training.evaluation

echo "Workflow complete. Check logs for details."

pkill -f "vllm serve"
echo "VLLM server processes terminated."
sleep 30