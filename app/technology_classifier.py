
# --------------------------------------------------
# 1. TECHNOLOGY CATEGORIES
# --------------------------------------------------

TECHNOLOGY_CATEGORIES = {

    "Frontend": [
        "React",
        "ReactJS",
        "Angular",
        "Vue",
        "HTML",
        "CSS",
        "Flutter"
    ],

    "Backend": [
        "Django",
        "Flask",
        "FastAPI",
        "Spring Boot",
        "Node.js",
        "Express",
        "ASP.NET"
    ],

    "Database": [
        "MySQL",
        "PostgreSQL",
        "MongoDB",
        "SQLite"
    ],

    "Cloud": [
        "AWS",
        "Azure",
        "Google Cloud"
    ]
}


# --------------------------------------------------
# 2. FIND TECHNOLOGIES IN TEXT
# --------------------------------------------------

def extract_technologies(text):

    found = {}

    for category, technologies in TECHNOLOGY_CATEGORIES.items():

        matched = []

        for technology in technologies:

            # Case-insensitive matching.
            if technology.lower() in text.lower():

                matched.append(technology)

        found[category] = matched

    return found


# --------------------------------------------------
# 3. TEST THE CLASSIFIER
# --------------------------------------------------

def main():

    sample_resume = """
    Developed a Hospital Management System using
    React, Django and MySQL.

    Built a Blood Donation Management System using
    Java Spring Boot and MySQL.

    Completed an internship involving Flutter.
    """

    results = extract_technologies(sample_resume)

    print("\nTechnology Analysis")
    print("-------------------")

    for category, technologies in results.items():

        print(f"\n{category}:")

        if technologies:

            for technology in technologies:

                print("-", technology)

        else:

            print("No technologies detected.")


if __name__ == "__main__":
    main()
