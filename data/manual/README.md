# Manual sources

Official pages that block scripts (seg-social.es uses a bot check), so they were read in a
browser and saved here as text, in the same format as the files in data/raw/. Also single
articles cut out of very long laws on boe.es (the URL points at the article), so one article
doesn't bring 160,000 characters of unrelated law with it.
`split_into_chunks.py` loads these together with data/raw/. They are committed to git
because they can't be re-downloaded automatically. Update them by hand when the page changes
(check the DOWNLOADED date).
