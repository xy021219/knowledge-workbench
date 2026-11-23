"""
采购场景 Tool 集合

每个 Tool 的 docstring 是 Agent 判断"何时调用"的唯一依据，
所以都写清楚：使用场景、触发条件、参数含义。

设计要点：
    - 只调用 integrations.py 的接口函数，不直接碰"外部系统"
    - 换真实系统时只改 integrations.py，本文件与 Agent 不动
"""

import json
from typing import Optional

from langchain.tools import tool

from . import integrations as ext


def _to_json(data) -> str:
    """统一序列化为 JSON 字符串"""
    return json.dumps(data, ensure_ascii=False, indent=2)


@tool
def query_material(material_code: str) -> str:
    """查询物料主数据（名称、分类、单位、默认供应商）。

    使用场景：用户问"XX 是什么物料/什么分类/单位是什么"、
    想确认物料编码是否存在时调用。

    参数:
        material_code: 物料编码，如 MAT-A001

    返回: 物料信息（名称、分类、单位、默认供应商）。
        物料不存在时返回 null。
    """
    result = ext.mock_query_material(material_code)
    return _to_json(result)


@tool
def query_material_price(material_code: str, supplier_code: Optional[str] = None) -> str:
    """查询物料的采购价格（可指定供应商，用于比价）。

    使用场景：用户问"XX 多少钱/采购价多少/哪家供应商便宜"、
    "XX 的报价是多少"时调用。

    参数:
        material_code:  物料编码，如 MAT-A001
        supplier_code:  供应商编码（可选）。不传时返回该物料所有供应商的报价，
                       传了则只返回该供应商的报价。

    返回: 物料价格信息（各供应商报价、币种、有效期）。物料无报价时返回 null。
    """
    result = ext.mock_query_material_price(material_code, supplier_code)
    return _to_json(result)


@tool
def query_supplier(supplier_code: str) -> str:
    """查询供应商信息（联系方式、主营、交货期、评级）。

    使用场景：用户问"XX 供应商是谁/联系方式/能供什么料/
    交货期多久"时调用。

    参数:
        supplier_code: 供应商编码，如 SUP-001

    返回: 供应商信息（名称、联系人、电话、主营、交货期、评级、
        以及其供应的物料列表）。
    """
    result = ext.mock_query_supplier(supplier_code)
    return _to_json(result)


@tool
def create_quotation_request(material_code: str, qty: int) -> str:
    """发起物料询价（RFQ）。

    使用场景：用户说"给 XX 询个价/发起询价/问一下 XX 的报价"、
    需要向供应商要报价时调用。

    参数:
        material_code: 物料编码，如 MAT-A001
        qty:           需要询价的数量（正整数）

    返回: 询价单信息（单号、物料、数量、状态）。
    """
    result = ext.mock_create_quotation_request(material_code, qty)
    return _to_json(result)


@tool
def create_purchase_order(
    supplier_code: str,
    material_code: str,
    qty: int,
    price: Optional[float] = None,
    need_date: Optional[str] = None,
) -> str:
    """创建采购订单（PO）。

    使用场景：用户说"下单/采购 XX 数量/创建采购订单"、
    确认好供应商和价格后要正式下单时调用。

    参数:
        supplier_code: 供应商编码，如 SUP-001
        material_code: 物料编码，如 MAT-A001
        qty:           采购数量（正整数）
        price:         单价（可选）。不传时自动取该物料对指定供应商的报价
        need_date:     需求日期（可选，格式 YYYY-MM-DD）。不传时按供应商交货期推算

    返回: 采购订单信息（单号、供应商、物料、数量、单价、总金额、交期）。
    """
    result = ext.mock_create_purchase_order(
        supplier_code, material_code, qty, price=price, need_date=need_date
    )
    return _to_json(result)


@tool
def list_purchase_orders() -> str:
    """查询已创建的采购订单列表。

    使用场景：用户问"有哪些采购订单/下单记录/PO 列表"时调用。

    返回: 采购订单列表（单号、供应商、物料、数量、金额、状态）。
    """
    result = ext.mock_list_purchase_orders()
    return _to_json(result)


# Agent 注册用的工具列表（可扩展：把新工具加进来即可）
SIM_TOOLS = [
    query_material,
    query_material_price,
    query_supplier,
    create_quotation_request,
    create_purchase_order,
    list_purchase_orders,
]
