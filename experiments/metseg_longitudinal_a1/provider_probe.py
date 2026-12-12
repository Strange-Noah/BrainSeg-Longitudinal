"""Read the frozen b1 provider state. Never print request bodies or URLs."""

BASE = 'mathewzhou/novo-metseg-p35-final-20261211-b1'


def observe(label, read):
    try:
        value = read()
    except Exception as error:
        response = getattr(error, 'response', None)
        status = getattr(response, 'status_code', None)
        print(f'{label}: {type(error).__name__} HTTP={status}', flush=True)
        return False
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
    def recent():
        rows = api.kernels_list(mine=True, sort_by='dateRun', page_size=20)
        return [str(row.last_run_time) for row in rows if row.ref == BASE]

    dataset = observe('dataset', lambda: api.dataset_status(BASE + '-input'))
    version = observe('notebook v1', lambda: api.kernels_status(BASE + '/1').status.name)
    latest = observe('notebook latest', lambda: api.kernels_status(BASE).status.name)
    observe('matching recent runs (UTC)', recent)
    if not (dataset and version and latest):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
