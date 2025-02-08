# Define the Python interpreter
PYTHON := python

# Define the directories to be formatted
SRC_DIRS := app

# Define the build directories to be cleaned
BUILD_DIRS := build dist

# Formatting target
.PHONY: format
format:
	@echo "Running black..."
	@black $(SRC_DIRS)
	@echo "Running isort..."
	@isort --line-length 119 . $(SRC_DIRS)

# Install dependencies target
.PHONY: install-deps
install-deps:
	@echo "Installing black..."
	@pip show black > /dev/null 2>&1 || pip install black
	@echo "Installing isort..."
	@pip show isort > /dev/null 2>&1 || pip install isort

# Cleaning target
.PHONY: clean
clean:
	@echo "Removing build directories..."
	@rm -rf $(BUILD_DIRS)
	@echo "Removing __pycache__ directories..."
	@find . -type d -name "__pycache__" -exec rm -rf {} +
	@echo "Removing .egg-info directories..."
	@find . -type d -name "*.egg-info" -exec rm -rf {} +

# Default target
.PHONY: all
all: install-deps format
