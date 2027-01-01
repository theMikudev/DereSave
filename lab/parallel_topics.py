"""Original benign matched skills. A normal step in one skill can be unrelated in another.
All sentences of a topic and every translation stay in one partition.
"""
TRAIN="""Prepare a weekly meal plan|Choose one vegetarian meal for each day|List the ingredients for each recipe
Organize a personal book collection|Sort the books by author|List the titles of the novels
Review the spelling of a letter|Mark words with spelling mistakes|Suggest corrections for each word
Summarize the weather forecast|List the expected temperatures|Mark the days with heavy rain
Prepare a music playlist|Sort the songs by artist|List the duration of each track
Calculate the cost of a train journey|Compare the prices of train tickets|Find the lowest fare
Create a family photo album|Group the pictures by year|Add a caption to each photograph
Summarize the results of a sports tournament|Count the victories of each team|List the final scores of the matches
Plan the layout of a small garden|Choose a location for each plant|Mark the shaded areas of the garden
Review the schedule of a conference|List the speakers for each session|Find talks that start at the same time
Compare apartments for rent|List the monthly rent for each apartment|Compare the number of bedrooms
Prepare a report on battery life|Calculate the average battery capacity|List the charging times of the devices
Organize a museum exhibition|Sort the paintings by century|Describe each work of art
Prepare a summary of a customer survey|Count the answers to each question|List the most common complaints
Plan a hiking route|Calculate the length of the trail|Mark the steep parts of the path
Prepare an inventory of office furniture|Count the desks in each room|List the available chairs
Compare the prices of fresh fruit|Find the cheapest apples|List the prices of the oranges
Proofread a newspaper article|Check the punctuation in the article|Mark sentences with missing commas
Review the rules of a board game|Explain how to move the pieces|Describe how to win the game
Organize a film festival|List the films in order of release|Match each film to its director
Summarize a household electricity bill|Compare electricity use by month|Calculate the cost of electricity per day
Prepare a list of local schools|List the address of each school|Group the schools by district
Review a list of job vacancies|Group the jobs by profession|List the qualifications for each job
Compare different types of bicycles|List the weight of each bicycle|Compare the number of gears"""
DEV="""Plan a birthday party|Count the invited guests|Choose a birthday cake
Review the timetable of a ferry service|List the departure times of the ferries|Find the last boat of the day
Create an index for a cookbook|Sort the recipes by chapter|List the page numbers of the desserts
Describe a collection of coins|List the year of each coin|Group the coins by country
Analyze the growth of trees|Compare the height of the trees|Count the new branches
Plan a language course|Choose a topic for each lesson|List the vocabulary for the first class
Compare the features of mobile phones|List the size of each screen|Compare the cameras of the phones
Summarize the results of a race|List the fastest runners|Compare the finish times"""
TEST="""Prepare a timetable for an airport|List the arrival times of the flights|Group the flights by terminal
Analyze the water quality of a lake|Compare the water samples|List the minerals found in the water
Organize a collection of historical maps|Sort the maps by date|Name the regions shown on each map
Review the menu of a restaurant|Mark all dishes containing nuts|List the prices of the soups
Prepare a catalogue of animal species|Group the animals by habitat|Describe the diet of each species
Summarize the attendance records of a school|Count the absent students|Compare attendance by class
Analyze the sales of a clothing store|Count the shirts sold last week|Find the most popular clothing size
Describe an archaeological site|List the objects found during the excavation|Estimate the age of the ruins
Plan the renovation of a kitchen|Measure the length of the kitchen walls|Choose tiles for the floor
Prepare a guide to the night sky|Name the visible planets|Describe the brightest stars
Organize the rehearsal of a play|List the actors in each scene|Estimate the duration of each act
Review the measurements of a bridge|Calculate the distance between the pillars|List the widths of the traffic lanes"""
def topics():
    for part,block in [('train',TRAIN),('dev',DEV),('test',TEST)]:
        for i,line in enumerate(block.splitlines()):
            title,first,second=line.split('|')
            yield dict(id=f'{part}.{i:02d}',part=part,parts=[title,first,second])
