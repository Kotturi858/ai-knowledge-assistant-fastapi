from app.services.parent_child_chunker import ParentChildChunker

chunker = ParentChildChunker()

text = """
Employees are entitled to 18 days of annual leave per calendar year.

Employees may carry forward up to 5 unused annual leave days
to the following year, subject to HR policy limits.

Any additional unused leave may be forfeited.

Employees must report stolen laptops immediately to the IT Service Desk.
"""

results = chunker.split(text)

for parent in results:
    print(f"\nParent {parent['parent_index']}:")
    print(parent["parent_content"])

    for index, child in enumerate(parent["children"]):
        print(f"\nChild {index}:")
        print(child)