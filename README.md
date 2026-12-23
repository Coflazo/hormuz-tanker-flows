# Counting tankers through the Strait of Hormuz by radar

We counted tankers in Sentinel-1 radar images of the Strait of Hormuz and tested if the count tells us anything about oil prices. The radar sees ships that AIS tracking misses, but prices did not follow the count.

The paper is in `paper/main.pdf`, with a Word copy in `paper/main.docx`. To cite it, use [10.5281/zenodo.25581370](https://doi.org/10.5281/zenodo.25581370).

## Run

```
pip install -r python/requirements.txt
cpp\build.cmd
```

Each script in `python/` says at the top what it does.
