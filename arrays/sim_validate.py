"""Predeclared holdout trials separate from exploratory screen."""

from simultaneous import Rig, trial, write


def validate():
    data = []
    for rig in [
        Rig(),
        Rig("opposed", 80),
        Rig("overlap", 80),
        Rig("split", 80),
        Rig("triple", 80),
        Rig("linear", shape="stagger"),
        Rig("opposed", 80, "stagger"),
        Rig("opposed", 80, "stagger", "mixed", 9, 15),
        Rig("linear", pings=3),
        Rig("opposed", 80, pings=3),
        Rig("low"),
        Rig("high"),
    ]:
        for name in "AB":
            tests = {"center": {}}
            if rig in [
                Rig(),
                Rig("opposed", 80),
                Rig("opposed", 80, "stagger", "mixed", 9, 15),
            ]:
                tests["lateral"] = {"lateral": 0.18}
            if rig.pings == 3:
                tests["drift"] = {"speed": 0.01}
                tests["jitter"] = {"jitter": 0.0005}
            for row in trial(rig, name, 40, range(55000, 55008), tests):
                data.append(row)
                write("results/sim_validate.csv", data)
            if rig in [Rig(), Rig("opposed", 80), Rig("low"), Rig("high")]:
                data.extend(trial(rig, name, 25, range(55000, 55008), {"center": {}}))
                write("results/sim_validate.csv", data)
        print(rig.label())


if __name__ == "__main__":
    validate()
