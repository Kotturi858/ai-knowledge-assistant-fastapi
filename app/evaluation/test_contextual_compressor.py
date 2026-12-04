
from app.services.contextual_compressor import ContextualCompressor

compressor = ContextualCompressor()

question = "What should I do if my company laptop is stolen?"

context = """
Employees must report lost or stolen company laptops immediately
to the IT Service Desk and their manager.

They must provide the device asset tag, last known location,
and approximate time of loss.

Company laptops are refreshed every four years.

Employees can request accessories through the procurement portal.
"""

compressed_context = compressor.compress(
    question=question,
    context=context
)

print("Original context:\n", context)
print("\nCompressed context:\n", compressed_context)
