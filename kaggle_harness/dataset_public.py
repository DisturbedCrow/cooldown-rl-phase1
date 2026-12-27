"""Make a Kaggle dataset public through the API (metadata update with settings.is_private = False).

    python kaggle_harness/dataset_public.py --account first vivekgupta008/cooldown-phase1-n-s0-weights
"""
import argparse
import os
import sys

from push_job import account


def make_public(ref, item):
    os.environ["KAGGLE_API_TOKEN"] = item["token"]
    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk.datasets.types.dataset_api_service import ApiGetDatasetMetadataRequest, ApiUpdateDatasetMetadataRequest
    from kagglesdk.datasets.types.dataset_types import DatasetSettings
    api = KaggleApi()
    api.authenticate()
    owner, slug = ref.split("/")
    with api.build_kaggle_client() as kaggle:
        get = ApiGetDatasetMetadataRequest()
        get.owner_slug, get.dataset_slug = owner, slug
        meta = kaggle.datasets.dataset_api_client.get_dataset_metadata(get)
        info = meta.info
        settings = DatasetSettings()
        for name in ("title", "subtitle", "description", "keywords", "licenses", "collaborators", "data",
                     "expected_update_frequency", "user_specified_sources"):
            value = getattr(info, name, None)
            if value not in (None, [], ""):
                try:
                    setattr(settings, name, value)
                except TypeError:
                    pass
        upd = ApiUpdateDatasetMetadataRequest()
        upd.owner_slug, upd.dataset_slug = owner, slug
        settings.is_private = False
        upd.settings = settings
        resp = kaggle.datasets.dataset_api_client.update_dataset_metadata(upd)
        errors = getattr(resp, "errors", None)
        return f"{ref}: {'errors ' + str(errors) if errors else 'updated'}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--account", required=True)
    p.add_argument("refs", nargs="+")
    args = p.parse_args()
    item = account(args.account)
    for ref in args.refs:
        print(make_public(ref, item))


if __name__ == "__main__":
    sys.exit(main())
