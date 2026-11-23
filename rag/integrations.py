"""
外部系统接口层（模拟实现）—— 采购场景

设计意图：
    所有"真实外部系统"的调用都收敛到这一个文件。
    Tool 层只调用本文件的函数，不关心具体实现。

换真实系统时只需改本文件（例如把 mock_query_material_price 换成
采购系统/ERP 的 API 调用、把 mock_create_purchase_order 换成
采购订单系统接口），Tool 和 Agent 完全不用动 —— 这就是"换一个接口"的抽象边界。

每个函数都是纯模拟：返回固定结构的数据，便于演示和测试。
"""

import json
import random
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional


# ============================================================
# 模拟数据（可替换为真实数据库/ERP/采购系统查询）
# ============================================================

# 物料主数据：物料编码 -> {名称, 分类, 单位, 默认供应商}
_MATERIALS: Dict[str, Dict[str, Any]] = {
    "MAT-A001": {"name": "钢板 Q235 3mm", "category": "原材料", "unit": "张", "default_supplier": "SUP-001"},
    "MAT-A002": {"name": "螺栓 M8x30", "category": "标准件", "unit": "个", "default_supplier": "SUP-002"},
    "MAT-A003": {"name": "电机 1.5kW", "category": "机电件", "unit": "台", "default_supplier": "SUP-003"},
    "MAT-B001": {"name": "铝型材 4040", "category": "原材料", "unit": "根", "default_supplier": "SUP-001"},
    "MAT-B002": {"name": "轴承 6205", "category": "标准件", "unit": "个", "default_supplier": "SUP-002"},
    "MAT-C001": {"name": "PLC 控制器", "category": "电子件", "unit": "台", "default_supplier": "SUP-004"},
    "MAT-C002": {"name": "电线 2.5mm²", "category": "电子件", "unit": "米", "default_supplier": "SUP-005"},
}

# 供应商主数据：供应商编码 -> {名称, 联系人, 电话, 主营, 交货期(天), 评级}
_SUPPLIERS: Dict[str, Dict[str, Any]] = {
    "SUP-001": {"name": "华东钢材有限公司", "contact": "王经理", "phone": "021-5555-1001", "specialty": "钢材/铝材", "lead_time_days": 7, "rating": "A"},
    "SUP-002": {"name": "精工标准件厂", "contact": "李工", "phone": "0512-5555-2002", "specialty": "标准件/轴承", "lead_time_days": 3, "rating": "A"},
    "SUP-003": {"name": "恒力电机有限公司", "contact": "张经理", "phone": "0755-5555-3003", "specialty": "电机", "lead_time_days": 10, "rating": "B"},
    "SUP-004": {"name": "中控自动化", "contact": "陈工", "phone": "010-5555-4004", "specialty": "PLC/控制器", "lead_time_days": 14, "rating": "A"},
    "SUP-005": {"name": "长通线缆厂", "contact": "赵经理", "phone": "0571-5555-5005", "specialty": "电线电缆", "lead_time_days": 5, "rating": "B"},
}

# 物料价格（含历史询价价）：物料编码 -> [{供应商, 价格, 币种, 有效期, 备注}]
_MATERIAL_PRICES: Dict[str, List[Dict[str, Any]]] = {
    "MAT-A001": [
        {"supplier": "SUP-001", "price": 285.0, "currency": "CNY", "valid_until": "2026-12-31", "remark": "含税含运费"},
        {"supplier": "SUP-002", "price": 310.0, "currency": "CNY", "valid_until": "2026-10-31", "remark": "不含税"},
    ],
    "MAT-A002": [
        {"supplier": "SUP-002", "price": 0.35, "currency": "CNY", "valid_until": "2026-12-31", "remark": ""},
    ],
    "MAT-A003": [
        {"supplier": "SUP-003", "price": 1250.0, "currency": "CNY", "valid_until": "2026-09-30", "remark": "含税"},
        {"supplier": "SUP-004", "price": 1380.0, "currency": "CNY", "valid_until": "2026-08-31", "remark": "含税含运费"},
    ],
    "MAT-B001": [
        {"supplier": "SUP-001", "price": 68.0, "currency": "CNY", "valid_until": "2026-12-31", "remark": "整根价格"},
    ],
    "MAT-B002": [
        {"supplier": "SUP-002", "price": 6.5, "currency": "CNY", "valid_until": "2026-12-31", "remark": ""},
    ],
    "MAT-C001": [
        {"supplier": "SUP-004", "price": 3200.0, "currency": "CNY", "valid_until": "2026-11-30", "remark": "含税"},
    ],
    "MAT-C002": [
        {"supplier": "SUP-005", "price": 1.2, "currency": "CNY", "valid_until": "2026-12-31", "remark": "按米计价"},
    ],
}

# 已创建的采购订单（便于 Agent 确认动作已执行）
_PURCHASE_ORDERS: List[Dict[str, Any]] = []

# 询价记录（便于 Agent 确认动作已执行）
_QUOTATION_REQUESTS: List[Dict[str, Any]] = []


# ============================================================
# 模拟外部接口（换真实系统时只改这里）
# ============================================================

def mock_query_material(material_code: str) -> Optional[Dict[str, Any]]:
    """模拟查询物料主数据。真实环境替换为 ERP/物料主数据接口。"""
    item = _MATERIALS.get(material_code)
    if not item:
        return None
    result = dict(item)
    result["material_code"] = material_code
    return result


def mock_query_material_price(material_code: str, supplier_code: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """模拟查询物料价格（各供应商报价）。真实环境替换为采购系统价格接口。"""
    prices = _MATERIAL_PRICES.get(material_code)
    if not prices:
        return None
    if supplier_code:
        prices = [p for p in prices if p["supplier"] == supplier_code]
        if not prices:
            return None
    result = dict(prices[0])  # 默认取第一条报价
    result["material_code"] = material_code
    result["material_name"] = _MATERIALS.get(material_code, {}).get("name", "未知")
    result["quotes"] = prices  # 全部报价（供 Agent 比价）
    return result


def mock_query_supplier(supplier_code: str) -> Optional[Dict[str, Any]]:
    """模拟查询供应商信息。真实环境替换为供应商管理系统接口。"""
    sup = _SUPPLIERS.get(supplier_code)
    if not sup:
        return None
    result = dict(sup)
    result["supplier_code"] = supplier_code
    # 附带该供应商供应的物料列表
    materials = [code for code, m in _MATERIALS.items() if m.get("default_supplier") == supplier_code]
    result["supplied_materials"] = [{"material_code": c, "name": _MATERIALS[c]["name"]} for c in materials]
    return result


def mock_create_purchase_order(
    supplier_code: str,
    material_code: str,
    qty: int,
    price: Optional[float] = None,
    need_date: Optional[str] = None,
) -> Dict[str, Any]:
    """模拟创建采购订单。真实环境替换为采购订单系统接口。

    未指定 price 时取该物料对默认/指定供应商的最新报价。
    """
    sup = _SUPPLIERS.get(supplier_code)
    mat = _MATERIALS.get(material_code)
    if not sup or not mat:
        return {"status": "failed", "error": "供应商或物料不存在"}

    if price is None:
        price_info = mock_query_material_price(material_code, supplier_code)
        price = price_info["quotes"][0]["price"] if price_info and price_info.get("quotes") else 0.0

    po_no = f"PO-2026-{random.randint(1000, 9999)}"
    order = {
        "po_no": po_no,
        "supplier_code": supplier_code,
        "supplier_name": sup["name"],
        "material_code": material_code,
        "material_name": mat["name"],
        "qty": qty,
        "unit": mat["unit"],
        "price": price,
        "currency": "CNY",
        "total_amount": round(price * qty, 2),
        "need_date": need_date or (datetime.now() + timedelta(days=sup.get("lead_time_days", 7))).strftime("%Y-%m-%d"),
        "status": "已创建",
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    _PURCHASE_ORDERS.append(order)
    return {"status": "created", "po_no": po_no, "order": order}


def mock_list_purchase_orders() -> List[Dict[str, Any]]:
    """模拟查询已创建的采购订单列表。"""
    return list(_PURCHASE_ORDERS)


def mock_create_quotation_request(material_code: str, qty: int) -> Dict[str, Any]:
    """模拟发起询价（RFQ）。真实环境替换为询价系统接口。"""
    mat = _MATERIALS.get(material_code)
    if not mat:
        return {"status": "failed", "error": f"物料 {material_code} 不存在"}
    rfq_no = f"RFQ-2026-{random.randint(1000, 9999)}"
    record = {
        "rfq_no": rfq_no,
        "material_code": material_code,
        "material_name": mat["name"],
        "qty": qty,
        "unit": mat["unit"],
        "requested_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "status": "询价中",
    }
    _QUOTATION_REQUESTS.append(record)
    return {"status": "created", "rfq_no": rfq_no, "request": record}


def _get_purchase_orders() -> List[Dict[str, Any]]:
    """返回已创建的采购订单（供 Agent 确认）"""
    return _PURCHASE_ORDERS
