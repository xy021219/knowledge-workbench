from sqlalchemy.engine.url import make_url


def database_name(url: str) -> str:
    name = make_url(url).database
    if not name:
        raise RuntimeError("数据库 URL 缺少库名")
    return name


def assert_distinct_databases(dev_url: str, test_url: str) -> None:
    dev_name = database_name(dev_url)
    test_name = database_name(test_url)
    if dev_name == test_name:
        raise RuntimeError(f"测试库和开发库不能是同一个：{dev_name}")
