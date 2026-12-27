# Dependency cache key

Atlas Build derives the dependency cache key from the lockfile.
When the lockfile changes, the next build installs dependencies from scratch and saves a new cache.
