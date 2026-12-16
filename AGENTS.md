# Project Instructions

## Project Overview

- This is an Intermediate Machine Learning course project.
- The goal is to find ground states or low-energy states of the Edwards-Anderson spin-glass model using reinforcement learning and graph neural networks.
- The implementation is inspired by DIRAC but may differ from the original algorithm.
- Use README.md and the reference papers as scientific references.

## Development Environment

- Conda environment: `IML_project`.
- Python 3.11.
- Use PyTorch and PyTorch Geometric.
- Record all new project dependencies in `environment.yml`.
- Do not install additional packages without approval.

## Coding Principles

- Prioritize simplicity, readability, and scientific correctness.
- Keep the implementation modular.
- Avoid unnecessary abstractions and complicated architectures.
- Document the dimensions and physical meanings of important tensors.
- Use consistent mathematical notation throughout the implementation.
- Use `numpy`-style docstring to functions and classes when asked to provide docstring, unless otherwise stated.
- When asked to change existing code, make as minimal changes as possible.

## Scientific Correctness

- Do not silently introduce physical or mathematical assumptions.
- Distinguish the original DIRAC algorithm from our modifications.
- Ask for clarification when the algorithm design is ambiguous.
- Ensure experiments are reproducible by controlling random seeds.

## Development Workflow

- Implement the project incrementally.
- Explain major design decisions before implementation.
- Do not modify unrelated files.
- Report changes, tests, assumptions, and unresolved issues.
- Do not start expensive training runs without approval.

## Git

- Do not create, delete, or switch branches without permission.
- Do not commit, push, merge, or rewrite Git history without permission.
- Do not overwrite existing user changes.