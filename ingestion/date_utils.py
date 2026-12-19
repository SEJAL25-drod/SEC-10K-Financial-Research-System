from datetime import datetime


def get_filing_date(filing):
    """
    Extract the filing date from an SEC filing object.
    """

    filing_date = getattr(filing, "filing_date", None)

    if filing_date is None:
        return None

    if isinstance(filing_date, datetime):
        return filing_date.date()

    return filing_date