"""AIM: Connect to the WRDS database. All download scripts use this file.

INPUTS
  - ~/.pgpass, the standard PostgreSQL password file on the user's computer (no password is
    stored in this repository)

OUTPUTS
  - A database connection; RAW is the local folder for the raw data

PROCESS
  1. Read the WRDS user name from ~/.pgpass.
  2. Open a secure connection. The database driver reads the password itself.

PLACE IN THE PAPER
  Step 0 of the data rebuild. Uses licensed data (CRSP and Compustat through WRDS). The files it
  creates stay on the local computer and are not in this repository.

DETAILS
Connection to WRDS using the credentials in ~/.pgpass (no password is stored here).

The main findings are listed at the end of this file.
"""
import os

RAW = "/Users/reza/Desktop/mfe-term_3/deep_learning1/project /datasets_new/raw"


def engine():
    import sqlalchemy as sa

    user = None
    with open(os.path.expanduser("~/.pgpass")) as f:
        for line in f:
            parts = line.strip().split(":")
            if parts[0].startswith("wrds-pgdata"):
                user = parts[3]
                break
    return sa.create_engine(
        f"postgresql://{user}@wrds-pgdata.wharton.upenn.edu:9737/wrds",
        connect_args={"sslmode": "require"},
    )

# ============================================================================
# FINDINGS AND RESULTS (from the saved results; see the files listed under OUTPUTS)
# ============================================================================
# - This script prepares data or files. It has no statistical results of its own.
