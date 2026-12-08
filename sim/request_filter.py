def filter_lookup_requests(records):
    """
    Keep only get/gets requests and return a list of object IDs.

    Each record has the format:
    timestamp, object_id, key_size, value_size,
    client_id, operation, ttl
    """
    requests = []

    for record in records:
        operation = record[5]

        if operation == "get" or operation == "gets":
            object_id = record[1]
            requests.append(object_id)

    return requests
