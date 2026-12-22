#!/bin/bash

set -e

IMAGE_TAG=$1

if [ -z "$IMAGE_TAG" ]; then
    echo "Error: Docker image tag was not provided."
    exit 1
fi

echo "Starting staging deployment..."
echo "Docker image: $IMAGE_TAG"
echo "Simulating update of the staging environment..."
echo "Staging deployment completed successfully."