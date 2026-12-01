def build_snapshot(title, profile=None, audit=None, eda=None,
                   experiment=None, figures=None, notes=None)
    # profile    -> output of profile()
    # audit      -> an AuditTrail (the cleaning steps applied)
    # eda        -> output of summarise() or run_eda results
    # experiment -> an Experiment (params, metrics, best run)
    # figures    -> list of image/HTML paths from the visualization module
    # every section is optional, so a partial pipeline still produces a report
    # returns a plain dict plus a timestamp