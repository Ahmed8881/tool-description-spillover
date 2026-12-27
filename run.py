"""Reproduce everything: download, embed, rank, analyse. Finished steps are skipped on a rerun."""
import analyze
import checks
import data
import embed
import sweep

if __name__ == "__main__":
    data.download()
    embed.main()
    sweep.main()
    analyze.main()
    checks.main()
