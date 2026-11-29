"""Ordered restoration tasks shared by data, expert banks, and router outputs."""

LEGACY_TASKS = ("noise", "blur", "jpeg")
PHOTO_TASKS = (*LEGACY_TASKS, "motion", "defocus", "lowlight", "haze")
AVAILABLE_TASKS = PHOTO_TASKS


def validate_tasks(tasks):
    if isinstance(tasks, str):
        raise TypeError("Expert tasks must be a sequence of task names")
    tasks = tuple(tasks)
    if not tasks or len(set(tasks)) != len(tasks) or any(t not in AVAILABLE_TASKS for t in tasks):
        raise ValueError(f"Expert tasks must be nonempty, unique, and chosen from {AVAILABLE_TASKS}")
    return tasks


def dataset_tasks(manifest):
    # Original caches/evaluation sets did not record their three-task vocabulary.
    return validate_tasks(manifest.get("tasks", LEGACY_TASKS))
