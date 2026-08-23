===== README CONTENTS ====

1. Project contents:
	i.      raw data
	ii.     hydraulic model
    iii.    scripts
	iv.     src
	v.      results
    vi.     rootdir
2. Running the Model
3. Running the Scripts

==========================

*** 1 PROJECTS CONTENTS *** 

i. RAW DATA
    training data (2018)
    - located in data/2018
    - leaks -> 2018_Leakages.csv
    - pressure -> 2018_SCADA_Pressures.csv

    evaluation data (2019)
    - located in data/2019
    - leaks -> 2019_Leakages.csv
    - pressure -> 2019_SCADA_Pressures.csv

ii. HYDRAULIC MODEL
    - located in data -> file "L-Town_Real.inp"  (model can be inspected using EPANET software - free to use)

iii. SCRIPTS
    run_ablation.py:
        - main script to run src files for all  runs
    combine_json_results.py:
        - combined all individual json run results (see below to run)
    results_stats.py:
        - extracts and runs statistical tests on results (see below to run) 

iv. SRC
    Contains all runtime files:

        ablation.py:
            - constants for ablation conditions and seeds 
            - ablation masking defined

        graph_builder.py:
            - builds the water network graph from .inp file
            - extracts node and edge features from hydraulic model
            - extracts sensors indices
            - maps pipe endpoints to u,v
            - pre-computes the distance to pipe - shortest-path from every node to each pipe

        dataset.py:
            - contains BattLeDIMDataset class
            - creates each pytorch dataset
            - reads pressure and leak data
            - normalises node / edge features and pressure time series
            - creates temporal window (default 24)
            - creates graph per dataset sample:
                - sets binary detection label
                - sets soft localisation target
                - uses distance to pipe for weighted loss

        model.py:
            - contains TemporalEncoder and LeakGNN model
            - GNN model:
                - node encoder
                - temporal encoder added to sensor nodee embeddings
                - 4 stacked NNConv layers - edge conditioned
                - detection head - outputs graph-level logit
                - localisation head - outputs logit per node
        train.py:
            - contains training and evaluation routines
            - weighted localisation losses
            - early stopping
            - calcs detection metrics 
            - calcs localisation metrics

v. RESULTS

    RAW RESULTS:
        - located in /results directory
        - Three saved per run (condition & seed) -> [.json, .npz, .pt] -> 63 total 
        - combined_results.json - combines all .json files for data analysis (see below to run)

    PROCESSED RESULTS:
        - located in /results/result_data
        - created using the results_stats.py script
        - outputs 5 .csv files with detection and localisation results used in report

vi. ROOT DIR

    - slurm_ablation.sh - slurm script used to run the model on viking
    - requirements.txt - dependencies
    - README.txt - this

*** 2 RUNNING THE MODEL***  

VIKING

    ***IMPORTANT*** before running:
    - there are several paths that have been redacted with XXX in the slurm_ablation.sh file. These need to be replaced.
    - Replace PLACEHOLDERS in the sbatch args: 
        --job-name=<INSERT_JOB_NAME>
        --account=<INSERT_PROJECT_CODE> 
        --output=<INSERT_OUTPUT_DIR>
        --error=<INSERT_LOG_DIR>
        --mail-user=<INSERT_EMAIL>

    - deps in requirements.txt used for testing locally - although GPU with large VRAM spec required
    - can directly using run_ablation.py locally with args without slurm_ablation.sh:
    - can run individual seeds or conditions using --seed and --condition args

    *** RUN TIME ***
    Full 21 runs -> expected run time is 8-12 hours depending on viking resource allocation and early stopping.


*** 3 RUNNING SCRIPTS ***

RESULTS SCRIPTS (after run)
    - run combine_json_results.py -> creates combined_results.json file
    - run results_stats.py for result aggregation and statistical testing -> uses the combined_results.json file

