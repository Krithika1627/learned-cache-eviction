import csv

def load_trace(path, max_requests=None):
    """
    Load a Twitter cache trace.

    Each valid record contains:
    timestamp, object_id, key_size, value_size,
    client_id, operation, ttl

    Returns a list of seven-element tuples.
    """
    requests = []

    with open(path, "r", newline="", encoding="utf-8") as file:
        reader = csv.reader(file)

        for row in reader:
            # The Twitter sample should contain seven columns.
            if len(row) != 7:
                continue

            try:
                timestamp = int(row[0])
                object_id = row[1]
                key_size = int(row[2])
                value_size = int(row[3])
                client_id = int(row[4])
                operation = row[5]
                ttl = int(row[6])
            except ValueError:
                continue

            # Reject records with missing IDs or negative sizes.
            if not object_id or key_size < 0 or value_size < 0:
                continue

            request = (
                timestamp,
                object_id,
                key_size,
                value_size,
                client_id,
                operation,
                ttl
            )

            requests.append(request)

            if max_requests is not None and len(requests) >= max_requests:
                break

    return requests
