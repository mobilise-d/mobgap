from collections.abc import Iterable
from typing import Any


def set_attrs_from_dict(obj: Any, attr_dict: dict[str, Any], *, key_postfix: str = "", key_prefix: str = "") -> None:
    """Set attributes of an object from a dictionary.

    Parameters
    ----------
    obj
        The object to set the attributes on.
    attr_dict
        The dictionary with the attributes to set.
    key_postfix
        A postfix to add to the key before setting the attribute.
        For example set it to "_" to add an underscore after each key and mark the attributes as results in the tpcp
        algorithms.
    key_prefix
        A prefix to add to the key before setting the attribute.
        For example set it to "_" to add an underscore before each key and mark the attributes as private.
    """
    for key, value in attr_dict.items():
        setattr(obj, f"{key_prefix}{key}{key_postfix}", value)


def invert_list_of_dicts(list_of_dicts: Iterable[dict[str, any]]) -> dict[str, list[any]]:
    """Invert a list of dictionaries.

    Parameters
    ----------
    list_of_dicts
        The list of dictionaries to invert.

    Returns
    -------
    dict
        The inverted dictionary.
    """
    inverted_dict = {}
    for key in list_of_dicts[0]:
        inverted_dict[key] = [d[key] for d in list_of_dicts]
    return inverted_dict
