"""Exact source fingerprints for reviewed compatibility across releases."""

# Pairs of source digests from f61d165 and this reviewed progress change.
_SOURCE_EQUIVALENCES = {
    "stage2_teacher": (
        "7ad0bba141ee9723d9e7a58fb55360a82a41abe1b78dc46fd2431b187c593921",
        "7125504a23b77cd3858d18a63d70d2ee0cd01782fdfa9e9b2d4eefda16bd5db8",
    ),
    "stage2_training": (
        "65a692a8373d79d267ec720ee11ee9d29aa684914513d4af437ecb9d964e85ef",
        "cc86dbfe5aa12116cddf7e2cf8bdfad3ee3509be4893626acf79be97d0c62db3",
        "ec0d76a5c4d095e6d4fa4f67d2e7933c00326d5e0318ff6fee398837d0b346a0",
    ),
    "stage3_training": (
        "02c4cc62600bde771c9205af3010a99434eb0a24d789f76f72220f3836990dbe",
        "9688d31d67929a989736efe97c92c60c4d138435329ea696006669acad7e6b8e",
        # Resolve unindexed CUDA to the current device without changing training.
        "38110c2a97a056c9e19741394f2c5f74f3cb85636f591b53e6e572fe0eb47721",
    ),
    "stage3_pipeline": (
        "3933661e27546a433fc4f89dfcc72dad73c50ff74096167889d888819543864f",
        "ea2a5c029bb0097a6a76fbf811d0c9c450e0ded0af27f91b1c7a10c695121ad6",
    ),
}


def compatible_source_hashes(component: str, current: str) -> tuple[str, ...]:
    """Keep exact matching after any further change to the fingerprinted source."""
    reviewed = _SOURCE_EQUIVALENCES[component]
    if current in reviewed:
        return (current, *reviewed[:reviewed.index(current)])
    return (current,)
