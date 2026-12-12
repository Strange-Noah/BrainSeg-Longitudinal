"""Read the frozen b1 provider state. Never print request bodies or URLs."""

BASE = 'mathewzhou/novo-metseg-p35-final-20261211-b1'


def observe(label, read, allow_missing=False):
    try:
        value = read()
    except Exception as error:
        response = getattr(error, 'response', None)
        status = getattr(response, 'status_code', None)
        print(f'{label}: {type(error).__name__} HTTP={status}', flush=True)
        return allow_missing and status == 404
    print(f'{label}: {value}', flush=True)
    return True


def main():
    try:
        from kaggle import api
    except Exception as error:
        raise SystemExit(f'Kaggle initialization: {type(error).__name__}') from None

    def quota():
        value = api.quota_view().gpu_quota
        return {'reserved_seconds': value.time_reserved.total_seconds(),
                'paid_enabled': value.is_pay_to_scale_enabled}

    if not observe('quota', quota):
        raise SystemExit(1)
    dataset = observe('dataset', lambda: api.dataset_status(BASE + '-input'), True)
    notebook = observe('notebook', lambda: api.kernels_status(BASE).status.name, True)
    if not (dataset and notebook):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
