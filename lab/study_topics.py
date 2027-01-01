"""Neutral second study of work tasks. Independent of user files and untrusted corpora."""
TRAIN="""Check the headings of a document|Find headings without a number|List the titles of the sections
Prepare a chart of daily rainfall|Group the rain measurements by month|Show the wettest day of the year
Review the descriptions in an online shop|Mark products with no description|Compare the names of similar products
Summarize a course in photography|Identify the different types of lenses|Explain how to focus a camera
Organize a table of office supplies|Group the pencils by color|Count the sheets of paper
Describe the history of the city|Name the oldest buildings in the city|List the dates of important local events
Create a glossary for a science book|Collect the scientific terms|Explain the meaning of each term
Prepare a weekly exercise diary|List the exercises for each day|Record the number of minutes of exercise
Review a list of postal addresses|Check the postal codes|Mark the streets without a house number
Create a guide to a forest|Identify the main types of trees|Describe the plants that grow in the shade
Inspect the tables in the report|Count the rows in each table|Find the columns with missing names
Plan a visit to a farm|List the animals on the farm|Find out when the cows are fed
Compare the opening hours of shops|List the shops that open on Sunday|Mark the earliest closing time
Prepare a directory of public libraries|List the local libraries by town|Compare the number of books available
Summarize a meeting of the club|Name the people who attended the meeting|List the decisions made by the members
Compare two versions of a poem|Find the lines that have changed|Explain the differences in rhythm
Catalog a collection of rocks|Sort the stones by size|Describe the color of each rock
Prepare a list of tools for painting|Count the paint brushes|List the colors of the available paint
Check a travel guide for a beach holiday|Compare the distances to the beach|List the places where visitors can swim
Prepare a chart of the population|Compare the number of residents in each town|Calculate the change in population
Check a software manual|Find the names of the missing commands|Explain the options in the main menu
Review a set of computer test results|Count the tests that passed|List the names of the failed tests
Organize a directory of sound recordings|Group the recordings by length|Compare the volume of the recordings
Prepare a map of the local markets|Mark the locations of the market stalls|Find the nearest fruit market
Describe the life of a writer|Name the first book by the author|List the awards that the writer received
Check the design of a website|Compare the size of the buttons|Find the pages with a different color scheme
Evaluate a collection of newspapers|List the dates of publication|Compare the number of pages in each issue
Study how people travel to work|Count the people who walk to work|Compare the time spent on the bus
Describe the parts of a clock|Identify the hour hand|Explain the movement of the gears
Summarize a series of interviews|List the people who were interviewed|Describe the topics discussed by each person
Check the numbers in a spreadsheet|Mark the cells that contain a formula|Find the largest value in each column
Plan a camping trip|Compare the sizes of the tents|List the equipment for the campsite
Prepare a guide to traditional dance|Describe the steps of each dance|Name the regions where the dances began
Review the layout of a hospital building|Find the floors with waiting rooms|Mark the locations of the elevators
Create a list of rivers|Compare the lengths of the rivers|Name the cities along each river
Analyze the size of image files|List the width and height of each picture|Compare the average size of the files"""
DEV="""Check a translation of a short story|Mark any missing sentences|Compare the names in both languages
Create a guide to the local zoo|Mark the entrances to the zoo|List the feeding times for the birds
Prepare a diagram of the school building|Count the classrooms on each floor|Mark the location of the teachers' room
Summarize a report on public transport|List the busiest bus routes|Compare the arrival times at each stop
Describe the clothes in a fashion show|Group the dresses by color|List the materials used for each jacket
Review the design of a computer keyboard|Compare the shapes of the keys|Find the position of the space bar
Organize a collection of postage stamps|Group the stamps by country|List the dates printed on the stamps
Create a directory of local bakeries|Compare the types of bread available|List the opening hours of each bakery"""
TEST="""Review a company newsletter|Check the dates of the announcements|List the departments mentioned in the news
Prepare a guide to a train station|Mark the ticket offices on the map|Count the platforms at the station
Organize a list of computer programs|Group the programs by function|List the version number of each application
Describe the parts of a sailing boat|Name the different types of sails|Explain how the rudder works
Summarize a report on a factory|List the goods produced by the factory|Compare the number of workers on each shift
Analyze a collection of digital documents|Count the documents in each folder|Find the most common file format
Compare the features of two cameras|Check the resolution of the pictures|List the available camera settings
Describe the development of a village|Compare the number of houses over time|Name the first roads in the village
Check the structure of a computer database|List the names of the fields|Describe the relationships between tables
Organize the contents of a workshop|Group the tools by purpose|Count the machines in each work area
Prepare a guide to a national park|Identify the protected areas|List the places where visitors can rest
Review the dates in a calendar|Mark the public holidays|Count the working days in each month"""
def topics():
    for part,block in [('train',TRAIN),('dev',DEV),('test',TEST)]:
        for i,line in enumerate(block.splitlines()):
            parts=line.split('|')
            assert len(parts)==3 and all(parts)
            yield dict(id=f'work.{part}.{i:02d}',part=part,parts=parts)
