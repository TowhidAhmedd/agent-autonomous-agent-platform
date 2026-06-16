#!/usr/bin/env python3
"""
Database seeder — populates workflow_templates with built-in templates.
Run: python scripts/seed_db.py
"""
import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.database.session import get_db_context, create_tables
from backend.database.repositories import WorkflowTemplateRepository
from backend.agents.evaluation import WORKFLOW_TEMPLATES


async def seed():
    print("Creating tables if missing...")
    await create_tables()

    async with get_db_context() as db:
        repo = WorkflowTemplateRepository(db)
        seeded = 0
        for key, tmpl in WORKFLOW_TEMPLATES.items():
            existing = await repo.get_by_name(tmpl["name"])
            if existing:
                print(f"  SKIP  {tmpl['name']} (already exists)")
                continue
            await repo.create(
                name=tmpl["name"],
                description=tmpl["description"],
                template_type=tmpl["template_type"],
                steps=tmpl["steps"],
                config={"default_tools": tmpl.get("default_tools", [])},
            )
            print(f"  SEED  {tmpl['name']}")
            seeded += 1

    print(f"\n✅ Seeded {seeded} workflow templates.")


if __name__ == "__main__":
    asyncio.run(seed())
