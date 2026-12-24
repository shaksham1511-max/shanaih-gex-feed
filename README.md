# shanaih-gex-feed

Runs `garuda_options_feed.py` every 5 minutes on GitHub Actions while ES trades and stores the ES / NQ / gold (GC) dealer-GEX
archive (`data/archive/<ROOT>_flow_<date>.jsonl`, one record per run) so the Shanaih GEX trail keeps filling in
while the trading laptop is off. The laptop merges the files into its own archive with `shanaih_cloud_sync.py`.
