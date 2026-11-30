"""Counterfactual option names and levers, shared by the forecaster, the agents and the orchestrator.
Kept free of torch so the agents' prompt code can be imported (and tested) without the ABM stack."""

CF_NAMES = {1: "all open", 2: "school closed, work open", 3: "school open, work closed", 4: "all closed"}
CF_LEVERS = {1: (0, 0), 2: (1, 0), 3: (0, 1), 4: (1, 1)}   # (school_closed, work_closed)
