-- Task 2: a note per forecast, e.g. "replay: made after the deadline; not sent". Run once in the SQL editor.
alter table task2_predictions add column if not exists note text;
