from decimal import Decimal

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.modules.product.models import Product


class ProductRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def find_by_category(self, category: str | None) -> list[Product]:
        # 组装查询条件
        # 1默认只查询active状态产品
        condition = [Product.status == "active"]
        # 如果有category，则添加category过滤
        if category:
            condition.append(Product.category == category)

        # 查询产品列表
        Products = await self.session.scalars(
            select(Product).where(*condition).order_by(Product.id.asc())
        )

        return Products.all()

    # 候选产品的查询方法
    async def find_candidates(
        self,
        categories: list[str],
        premium_min: Decimal | None,
        limit_per_category: int,
    ) -> list[Product]:
        # 每个险种查limit_per_category条，所以先定义list，收集结果
        candidate_products: list[Product] = []

        # 利用dict去重，并保留调用方传入的险种顺序，然后遍历逐个查询
        for category in dict.fromkeys(categories):
            conditions = [
                Product.status == "active",
                Product.category == category,
            ]
            if premium_min is not None:
                conditions.append(Product.min_premium < premium_min)

            products = await self.session.scalars(
                select(Product)
                .where(*conditions)
                .order_by(
                    Product.min_premium.asc().nullslast(),
                    Product.id.asc(),
                )
                .limit(limit_per_category)
            )
            candidate_products.extend(products.all())

        return candidate_products
