# Paired Qwen4 review analyses

Extract the anonymous software and data archives into the same directory. The archived endpoint records come from the acl18_service study. Run the review analysis with Python 3.10 or later.

    python acl19_review/paired_review.py acl18_service/data /tmp/paired-review.json

The script verifies input hashes and matching question IDs before computing paired changes. Quality intervals resample questions within subject. Factorial effects first average the matching recipe contrasts for each question. Warmed runtime intervals resample the matched prompts and condition on the observed resident workers and run order. Both analyses use 10,000 seeded bootstrap draws.
