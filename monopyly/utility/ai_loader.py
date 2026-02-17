import os
import sys
import inspect
import importlib
import importlib.util


def _find_derived_classes(package, base_class):
    '''
    Finds classes exposed by the package which derive from base_class.

    An *instance* of each object of the types found is returned in
    a list.
    '''
    results = []

    # We look through the members of the package...
    members = inspect.getmembers(package)
    for member in members:
        try:
            # We check if the member is a class...
            member_type = member[1]
            if not inspect.isclass(member_type):
                continue

            # It is a class, so we create an instance to check
            # if it is derived from base_class...
            instance = member_type()
            if isinstance(instance, base_class):
                results.append(instance)
        except:
            continue

    return results


def load_ais(root_folder="AIs"):
    '''
    Finds packages containing AIs from the given folder and returns
    a list of the AI objects they contain.
    '''
    from ..game import PlayerAIBase

    # Ensure the folder is on sys.path so subpackages can be imported
    abs_root = os.path.abspath(root_folder)
    if abs_root not in sys.path:
        sys.path.insert(0, abs_root)

    # We find the AI package folders...
    ai_folders = [item for item in os.listdir(root_folder)
                  if os.path.isdir(os.path.join(root_folder, item))]

    # We loop through the packages...
    ais = []
    for ai_folder in ai_folders:
        # We load each package using importlib...
        package_folder = os.path.join(root_folder, ai_folder)
        init_path = os.path.join(package_folder, "__init__.py")
        if not os.path.isfile(init_path):
            continue
        spec = importlib.util.spec_from_file_location(
            ai_folder,
            init_path,
            submodule_search_locations=[package_folder]
        )
        if spec is None:
            continue
        ai_package = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(ai_package)
        except Exception:
            continue

        # We find the classes they expose that are derived from the
        # base AI class...
        ais_in_package = _find_derived_classes(ai_package, PlayerAIBase)
        ais.extend(ais_in_package)

    return ais