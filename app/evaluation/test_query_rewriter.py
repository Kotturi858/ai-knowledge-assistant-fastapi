from app.services.query_rewriter import QueryRewriter


rewriter = QueryRewriter()

questions = [
    "My laptop is gone. What should I do?",
    "Can I save some leave for next year?",
    "Someone keeps sending MFA requests. What now?"
]

for question in questions:

    rewritten = rewriter.rewrite(question)

    print("\nOriginal:", question)
    print("Rewritten:", rewritten)